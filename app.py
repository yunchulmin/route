
from flask_cors import CORS
import webbrowser
import os
from flask import Flask, jsonify, request, render_template
from threading import Timer, Thread
import networkx as nx
import simpy
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical
import torch.nn.functional as F
import json
import traceback

app = Flask(__name__)
CORS(app)

TOPOLOGY_DIR = os.path.join(os.path.dirname(__file__), 'topologies')

# --- 전역 변수 ---
g_trained_model = {
    'policy_state_dict': None,
    'training_log': None,
    'reward_log': None,
    'rl_preset': None
}
g_status = {
    'status': 'idle', # idle, running, completed, error
    'message': 'Idle',
    'current_time': 0,
    'total_time': 0,
    'result': None
}

# --- 시뮬레이션 상수 정의 ---
NODE_PROCESSING_DELAY = 0.1
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# --- PPO 관련 클래스 ---
class Memory:
    def __init__(self): self.actions, self.states, self.logprobs, self.rewards, self.is_terminals, self.values = [], [], [], [], [], []
    def clear_memory(self): del self.actions[:]; del self.states[:]; del self.logprobs[:]; del self.rewards[:]; del self.is_terminals[:]; del self.values[:]

class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(ActorCritic, self).__init__()
        self.actor = nn.Sequential(nn.Linear(state_dim, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, action_dim))
        self.critic = nn.Sequential(nn.Linear(state_dim, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
    
    def forward(self, state): return self.actor(state)

    def act(self, state, valid_actions_mask, deterministic=False):
        action_logits = self.actor(state)
        action_logits[~valid_actions_mask] = -1e10
        action_probs = F.softmax(action_logits, dim=-1)
        dist = Categorical(action_probs)
        
        if deterministic:
            action = torch.argmax(action_probs, dim=-1)
        else:
            action = dist.sample()
            
        action_logprob = dist.log_prob(action)
        state_value = self.critic(state)
        return action.detach(), action_logprob.detach(), state_value.detach()

    def evaluate(self, state, action):
        action_logits = self.actor(state)
        action_probs = F.softmax(action_logits, dim=-1)
        dist = Categorical(action_probs)
        action_logprobs = dist.log_prob(action)
        dist_entropy = dist.entropy()
        state_value = self.critic(state)
        return action_logprobs, state_value.squeeze(-1), dist_entropy

class PPOAgent:
    def __init__(self, state_dim, action_dim, lr, betas, gamma, K_epochs, eps_clip, gae_lambda=0.95):
        self.policy = ActorCritic(state_dim, action_dim).to(DEVICE)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr, betas=betas)
        self.policy_old = ActorCritic(state_dim, action_dim).to(DEVICE)
        self.MseLoss = nn.MSELoss()
        self.memory = Memory()
        self.gamma, self.eps_clip, self.K_epochs, self.gae_lambda = gamma, eps_clip, K_epochs, gae_lambda

    def select_action(self, state, valid_actions_mask, deterministic=False):
        state = torch.FloatTensor(state).to(DEVICE)
        valid_actions_mask = torch.BoolTensor(valid_actions_mask).to(DEVICE)
        return self.policy_old.act(state, valid_actions_mask, deterministic)

    def _compute_advantages_and_returns(self):
        raw_returns = []
        discounted_reward = 0
        for reward, is_terminal in zip(reversed(self.memory.rewards), reversed(self.memory.is_terminals)):
            if is_terminal: discounted_reward = 0
            discounted_reward = reward + (self.gamma * discounted_reward)
            raw_returns.insert(0, discounted_reward)
        
        raw_returns = torch.tensor(raw_returns, dtype=torch.float32).to(DEVICE)
        
        values = torch.squeeze(torch.stack(self.memory.values), 1).to(DEVICE).detach()

        advantages = raw_returns.detach() - values
        
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-5)
        
        return advantages.detach(), raw_returns.detach()

    def update(self):
        old_states = torch.squeeze(torch.stack(self.memory.states).to(DEVICE), 1).detach()
        old_actions = torch.stack(self.memory.actions).to(DEVICE).detach()
        old_logprobs = torch.stack(self.memory.logprobs).to(DEVICE).detach()
        advantages, returns = self._compute_advantages_and_returns()
        for _ in range(self.K_epochs):
            logprobs, state_values, dist_entropy = self.policy.evaluate(old_states, old_actions)
            ratios = torch.exp(logprobs - old_logprobs.detach())
            surr1, surr2 = ratios * advantages, torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            loss = -torch.min(surr1, surr2) + 0.5 * self.MseLoss(state_values, returns) - 0.01 * dist_entropy
            self.optimizer.zero_grad(); loss.mean().backward(); self.optimizer.step()
        self.policy_old.load_state_dict(self.policy.state_dict()); self.memory.clear_memory()

# --- 시뮬레이션 관련 클래스 및 함수 ---
class Packet: # (변경 없음)
    def __init__(self, id, src, dst, time): self.packet_id, self.source, self.destination, self.creation_time = id, src, dst, time; self.path, self.current_node, self.trajectory, self.trajectory_processed = [], src, [], False
class Node: # (변경 없음)
    def __init__(self, env, id, cap, proto, agent=None): self.env, self.node_id, self.store, self.routing_protocol, self.agent = env, id, simpy.Store(env, capacity=cap), proto, agent; self.packets_received, self.packets_sent, self.packets_dropped, self.total_delay = 0,0,0,0
    def process_packet(self, packet): self.packets_received += 1; packet.path.append(self.node_id); yield self.env.timeout(NODE_PROCESSING_DELAY); self.total_delay += NODE_PROCESSING_DELAY
    def put(self, packet): 
        if len(self.store.items) < self.store.capacity: self.store.put(packet)
        else: self.packets_dropped += 1

class NetworkSimulator:
    def __init__(self, env, G, proto, rl_preset=None, events=None, is_eval=False, total_sim_time=1000, pretrained_policy=None):
        self.env, self.base_graph, self.graph, self.routing_protocol, self.rl_preset = env, G.copy(), G.copy(), proto, rl_preset
        self.event_sequence, self.is_evaluation, self.total_sim_time = events, is_eval, total_sim_time
        self.packets_completed, self.packets_generated, self.total_packet_delay, self.total_hops = 0,0,0,0
        self.packet_id_counter, self.energy_per_hop = 0, 1.0
        self.performance_log, self.reward_log, self.reward_weights, self.edge_usage = [], [], {}, {}
        self.node_to_idx = {node_id: i for i, node_id in enumerate(self.base_graph.nodes())}
        self.idx_to_node = {i: node_id for node_id, i in self.node_to_idx.items()}
        self.state_dim, self.action_dim = len(self.base_graph.nodes())*3, len(self.base_graph.nodes())
        if self.routing_protocol == 'fdppo':
            ppo_params = self._apply_rl_preset()
            self.ppo_agents = {node_id: PPOAgent(self.state_dim, self.action_dim, **ppo_params) for node_id in self.base_graph.nodes()}
            if pretrained_policy:
                for agent in self.ppo_agents.values(): agent.policy.load_state_dict(pretrained_policy); agent.policy_old.load_state_dict(pretrained_policy)
            self.nodes = {node_id: Node(env, node_id, 100, proto, agent=self.ppo_agents.get(node_id)) for node_id in self.base_graph.nodes()}
            if not self.is_evaluation: self.env.process(self.federated_aggregator()); self.env.process(self.monitor_performance(10))
        else: self.nodes = {node_id: Node(env, node_id, 100, proto) for node_id in self.base_graph.nodes()}
        if self.event_sequence: self.env.process(self.event_handler())
    
    def _apply_rl_preset(self):
        presets = {
            'energy-saver': ({'alpha1': 0.5, 'alpha2': 0.2, 'alpha3': 0.3}, {'lr': 0.0001, 'gamma': 0.99, 'K_epochs': 10, 'eps_clip': 0.1}),
            'low-latency': ({'alpha1': 0.2, 'alpha2': 0.5, 'alpha3': 0.3}, {'lr': 0.0005, 'gamma': 0.95, 'K_epochs': 5, 'eps_clip': 0.2}),
            'high-resilience': ({'alpha1': 0.2, 'alpha2': 0.2, 'alpha3': 0.6}, {'lr': 0.00025, 'gamma': 0.99, 'K_epochs': 4, 'eps_clip': 0.2})
        }
        self.reward_weights, ppo_params = presets.get(self.rl_preset, ({'alpha1': 0.3, 'alpha2': 0.3, 'alpha3': 0.4}, {'lr': 0.00025, 'gamma': 0.99, 'K_epochs': 4, 'eps_clip': 0.2}))
        ppo_params['betas'] = (0.9, 0.999); ppo_params['gae_lambda'] = 0.95
        return ppo_params

    def _get_state(self, curr, dest):
        state, n = np.zeros(self.state_dim), len(self.base_graph.nodes())
        state[self.node_to_idx.get(curr,0)], state[n+self.node_to_idx.get(dest,0)] = 1,1
        for id, idx in self.node_to_idx.items():
            if self.graph.has_node(id): state[2*n+idx]=1.0
        return state

    def choose_next_hop_rl(self, packet):
        curr, dest = packet.current_node, packet.destination
        if not self.graph.has_node(curr): return None
        agent, state = self.nodes[curr].agent, self._get_state(curr, dest)
        neighbors = list(self.graph.neighbors(curr))
        if not neighbors: return None
        mask = np.zeros(self.action_dim, dtype=bool); mask[[self.node_to_idx[n] for n in neighbors]] = True
        action_idx, log_prob, value = agent.select_action(state, mask, deterministic=self.is_evaluation)
        next_hop = self.idx_to_node[action_idx.item()]
        if not self.is_evaluation: packet.trajectory.append((state, action_idx, log_prob, value, curr))
        return next_hop

    def choose_next_hop_ospf(self, curr, dest):
        try:
            path = nx.shortest_path(self.graph, source=curr, target=dest)
            return path[1] if len(path) > 1 else None
        except (nx.NetworkXNoPath, nx.NodeNotFound): return None

    def continuous_packet_source(self, total_packets, total_sim_time):
        avg_interval = total_sim_time / total_packets if total_packets > 0 else 0
        while self.env.now < total_sim_time:
            if avg_interval > 0:
                yield self.env.timeout(np.random.exponential(avg_interval))
            if self.packets_generated >= total_packets:
                break
            
            source, dest = np.random.choice(list(self.base_graph.nodes()), 2, replace=False)
            self.packet_id_counter += 1
            packet = Packet(self.packet_id_counter, int(source), int(dest), self.env.now)
            self.packets_generated += 1
            self.env.process(self.send_packet(packet))

    def packet_generator(self, num_packets, source, dest, interval):
        for _ in range(num_packets):
            yield self.env.timeout(interval)
            self.packet_id_counter += 1
            packet = Packet(self.packet_id_counter, source, dest, self.env.now)
            self.packets_generated += 1
            self.env.process(self.send_packet(packet))

    def send_packet(self, packet):
        for _ in range(len(self.base_graph.nodes())):
            if packet.current_node == packet.destination: break
            if not self.graph.has_node(packet.current_node):
                if self.routing_protocol=='fdppo' and not self.is_evaluation: self._process_trajectory(packet, False)
                self.nodes[packet.current_node].packets_dropped+=1; return
            node = self.nodes[packet.current_node]
            yield self.env.process(node.process_packet(packet))
            next_hop = self.choose_next_hop_ospf(packet.current_node, packet.destination) if self.routing_protocol == 'ospf' else self.choose_next_hop_rl(packet)
            if next_hop is None:
                if self.routing_protocol=='fdppo' and not self.is_evaluation: self._process_trajectory(packet, False)
                self.nodes[packet.current_node].packets_dropped+=1; break
            
            edge = tuple(sorted((packet.current_node, next_hop)))
            self.edge_usage[edge] = self.edge_usage.get(edge, 0) + 1

            yield self.env.timeout(0.5); self.total_hops+=1; self.nodes[packet.current_node].packets_sent+=1; packet.current_node = next_hop
        if packet.current_node == packet.destination:
            self.packets_completed+=1; self.total_packet_delay+=(self.env.now - packet.creation_time)
            if self.routing_protocol=='fdppo' and not self.is_evaluation: self._process_trajectory(packet, True)
        elif self.routing_protocol=='fdppo' and not self.is_evaluation: self._process_trajectory(packet, False)

    def _process_trajectory(self, packet, success):
        if packet.trajectory_processed or not packet.trajectory: return
        packet.trajectory_processed = True; num_steps = len(packet.trajectory)
        a1,a2,a3 = self.reward_weights.get('alpha1',0.3), self.reward_weights.get('alpha2',0.4), self.reward_weights.get('alpha3',0.3)
        rewards = [(-a1*self.energy_per_hop - a2*(NODE_PROCESSING_DELAY+0.5))] * num_steps
        rewards[-1] += a3*10.0 if success else -a3*10.0
        is_terminals = [False]*(num_steps-1)+[True]
        for i, (state, action, logprob, value, node_id) in enumerate(packet.trajectory):
            agent = self.nodes[node_id].agent
            agent.memory.states.append(torch.FloatTensor(state).reshape(1,-1)); agent.memory.actions.append(action); agent.memory.logprobs.append(logprob)
            agent.memory.values.append(value); agent.memory.rewards.append(rewards[i]); agent.memory.is_terminals.append(is_terminals[i])

    def federated_aggregator(self):
        while True:
            yield self.env.timeout(10) # 업데이트 주기 10초로 변경
            active_agents = [agent for agent in self.ppo_agents.values() if agent.memory.rewards]
            if active_agents:
                total_rewards, total_steps = 0, 0
                for agent in active_agents: total_rewards += sum(agent.memory.rewards); total_steps += len(agent.memory.rewards)
                if total_steps > 0: self.reward_log.append({'time': self.env.now, 'reward': total_rewards / total_steps})
            
            for agent in active_agents: agent.update()
            
            if not active_agents: continue
            
            state_dicts = [agent.policy.state_dict() for agent in active_agents]
            avg_weights = {k: torch.div(torch.sum(torch.stack([sd[k] for sd in state_dicts]), dim=0), len(state_dicts)) for k in state_dicts[0]}
            for agent in self.ppo_agents.values(): agent.policy.load_state_dict(avg_weights); agent.policy_old.load_state_dict(avg_weights)

    def get_global_policy_state_dict(self): return next(iter(self.ppo_agents.values())).policy.state_dict() if self.ppo_agents else None

    def event_handler(self):
        for event in self.event_sequence:
            if self.env.now < event['time']: yield self.env.timeout(event['time'] - self.env.now)
            node_id = event['node']
            if event['type'] == 'off' and self.graph.has_node(node_id): self.graph.remove_node(node_id)
            elif event['type'] == 'on' and not self.graph.has_node(node_id):
                self.graph.add_node(node_id)
                for neighbor in self.base_graph.neighbors(node_id):
                    if self.graph.has_node(neighbor): self.graph.add_edge(node_id, neighbor)

    def monitor_performance(self, interval):
        global g_status
        while True:
            yield self.env.timeout(interval)
            g_status['current_time'] = self.env.now
            self.performance_log.append({'time': self.env.now, **self.calculate_metrics()})

    def calculate_metrics(self):
        pdr = self.packets_completed/self.packets_generated if self.packets_generated > 0 else 0
        latency = self.total_packet_delay/self.packets_completed if self.packets_completed > 0 else 0
        energy = self.packets_completed/(self.total_hops*self.energy_per_hop) if self.total_hops > 0 else 0
        loads = [n.packets_received for n in self.nodes.values()]
        return {"pdr": pdr, "latency": latency, "energy_efficiency": energy, "load_balance_std": np.std(loads) if loads else 0}

# --- 결과 분석용 텍스트 (변경 없음) ---
METRIC_EXPLANATIONS = {
    "pdr": {"title": "PDR (Packet Delivery Ratio / 전송 신뢰도)", "formula": "산출식: 성공적으로 도착한 패킷 수 / 전체 생성된 패킷 수", "description": "네트워크가 얼마나 안정적으로 패킷을 목적지까지 전달하는지를 나타냅니다. 1에 가까울수록 신뢰도가 높습니다."},
    "latency": {"title": "Latency (지연 시간)", "formula": "산출식: (모든 성공 패킷의 총 지연 시간 합) / (성공적으로 도착한 패킷 수)", "description": "패킷 하나가 출발지에서 목적지까지 도달하는 데 걸리는 평균 시간입니다. 낮을수록 좋습니다."},
    "energy_efficiency": {"title": "Energy Efficiency (에너지 효율)", "formula": "산출식: 성공적으로 도착한 패킷 수 / 모든 패킷의 총 이동 홉 수", "description": "단위 에너지(홉)를 소모하여 얼마나 많은 패킷을 성공적으로 전달했는지를 나타냅니다. 높을수록 효율적입니다."},
    "load_balance_std": {"title": "Load Balancing (부하 분산 / 표준편차)", "formula": "산출식: 모든 노드가 수신한 패킷 수의 표준편차", "description": "네트워크 트래픽이 여러 노드에 얼마나 고르게 분산되었는지를 나타냅니다. 값이 낮을수록(0에 가까울수록) 부하가 균등하게 분산된 것입니다."}
}

# --- 백그라운드 실행 함수 ---
def run_training_in_background(params):
    global g_status, g_trained_model
    try:
        gml_path = os.path.join(TOPOLOGY_DIR, f"{params['topology']}.gml")
        G = nx.read_gml(gml_path, label='id', destringizer=int)
        nodes_list = list(G.nodes())
        
        g_status['message'] = '학습 이벤트 생성 중...'
        training_event_path = generate_and_save_events(nodes_list, total_time=params['training_time'], interval=params['event_interval'], filename="training_events.json")
        with open(training_event_path, 'r') as f: training_events = json.load(f)
        
        g_status['message'] = '학습 시뮬레이터 초기화 중...'
        training_env = simpy.Environment()
        simulator = NetworkSimulator(training_env, G, 'fdppo', rl_preset=params['rl_preset'], events=training_events, is_eval=False, total_sim_time=params['training_time'])
        
        training_env.process(simulator.continuous_packet_source(params['training_packets'], params['training_time']))
        
        g_status['message'] = f"학습 시뮬레이션 실행 중... (총 {params['training_time']}초)"
        training_env.run(until=params['training_time'])
        
        g_status['message'] = '학습 결과 취합 중...'
        g_trained_model['policy_state_dict'] = simulator.get_global_policy_state_dict()
        g_trained_model['training_log'] = simulator.performance_log
        g_trained_model['reward_log'] = simulator.reward_log
        g_trained_model['rl_preset'] = params['rl_preset']
        training_edge_usage = {str(k): v for k, v in simulator.edge_usage.items()}
        g_trained_model['training_edge_usage'] = training_edge_usage
        
        g_status['status'] = 'completed'
        g_status['message'] = '학습 완료.'
        g_status['result'] = {
            "message": "Training completed successfully.", 
            "log": simulator.performance_log, 
            "reward_log": simulator.reward_log,
            "edge_usage": training_edge_usage
        }

    except Exception as e:
        g_status['status'] = 'error'
        g_status['message'] = f'오류 발생: {e}'
        traceback.print_exc()

# --- Flask 라우트 ---
@app.route('/')
def index(): return render_template('index.html')

@app.route('/favicon.ico')
def favicon():
    return '', 204

@app.route('/status')
def status(): return jsonify(g_status)

@app.route('/topologies', methods=['GET'])
def get_topologies(): return jsonify(["GRID8x8"])

@app.route('/topology/<name>', methods=['GET'])
def get_topology(name):
    try:
        gml_path = os.path.join(TOPOLOGY_DIR, f"{name}.gml")
        G = nx.read_gml(gml_path, label='id', destringizer=int)
        nodes_list = list(G.nodes(data=True))
        if not nodes_list: return jsonify({'nodes': [], 'links': []})
        last_node_id = max(node_id for node_id, _ in nodes_list)
        nodes = []
        for node_id, attrs in nodes_list:
            node_data = {'id': str(node_id), 'label': str(attrs.get('label', node_id))}
            node_data['fx'] = 0 # Default value
            node_data['fy'] = 0 # Default value
            if 'graphics' in attrs:
                if 'x' in attrs['graphics']:
                    node_data['fx'] = attrs['graphics']['x']
                if 'y' in attrs['graphics']:
                    node_data['fy'] = attrs['graphics']['y']
            if node_id == 0: node_data['is_special'] = 'first'
            elif node_id == last_node_id: node_data['is_special'] = 'last'
            nodes.append(node_data)
        links = [{'source': str(u), 'target': str(v)} for u, v in G.edges()]
        return jsonify({'nodes': nodes, 'links': links})
    except Exception as e: return jsonify({"error": f"Error processing topology: {str(e)}"}), 500

# Helper function to get RL preset data
def _get_rl_preset_data():
    presets_raw = {
        'balanced-performance': ({'alpha1': 0.3, 'alpha2': 0.3, 'alpha3': 0.4}, {'lr': 0.00025, 'gamma': 0.99, 'K_epochs': 4, 'eps_clip': 0.2}),
        'energy-saver': ({'alpha1': 0.5, 'alpha2': 0.2, 'alpha3': 0.3}, {'lr': 0.0001, 'gamma': 0.99, 'K_epochs': 10, 'eps_clip': 0.1}),
        'low-latency': ({'alpha1': 0.2, 'alpha2': 0.5, 'alpha3': 0.3}, {'lr': 0.0005, 'gamma': 0.95, 'K_epochs': 5, 'eps_clip': 0.2}),
        'high-resilience': ({'alpha1': 0.2, 'alpha2': 0.2, 'alpha3': 0.6}, {'lr': 0.00025, 'gamma': 0.99, 'K_epochs': 4, 'eps_clip': 0.2})
    }
    rl_preset_data = {}
    for name, (reward_weights, ppo_params_base) in presets_raw.items():
        ppo_params = ppo_params_base.copy()
        ppo_params['betas'] = (0.9, 0.999)
        ppo_params['gae_lambda'] = 0.95
        rl_preset_data[name] = {
            'reward_weights': reward_weights,
            'ppo_params': ppo_params
        }
    return rl_preset_data

@app.route('/rl_presets', methods=['GET'])
def get_rl_presets():
    return jsonify(_get_rl_preset_data())

def generate_and_save_events(nodes_list, total_time, interval, filename, seed=42):
    np.random.seed(seed)
    events, active_nodes, inactive_nodes = [], set(nodes_list), set()
    for t in range(interval, int(total_time), interval):
        if len(active_nodes) > 2:
            node_off = np.random.choice(list(active_nodes))
            events.append({'time': t, 'type': 'off', 'node': int(node_off)})
            active_nodes.remove(node_off); inactive_nodes.add(node_off)
        if inactive_nodes:
            node_on = np.random.choice(list(inactive_nodes))
            events.append({'time': t, 'type': 'on', 'node': int(node_on)})
            inactive_nodes.remove(node_on); active_nodes.add(node_on)
    filepath = os.path.join(TOPOLOGY_DIR, filename)
    with open(filepath, 'w') as f: json.dump(events, f, indent=2)
    return filepath

@app.route('/train', methods=['POST'])
def train_model():
    global g_status
    data = request.get_json()
    params = {
        'topology': data.get('topology', 'GRID8x8'),
        'rl_preset': data.get('rl_preset'),
        'event_interval': 10,
        'training_time': data.get('training_time', 500),
        'training_packets': data.get('training_packets', 1000)
    }
    g_status = {'status': 'running', 'message': '학습 요청 수신...', 'current_time': 0, 'total_time': params['training_time'], 'result': None}
    thread = Thread(target=run_training_in_background, args=(params,))
    thread.start()
    return jsonify({"message": "Training started."}), 202

@app.route('/simulate', methods=['POST'])
def simulate():
    if g_trained_model['policy_state_dict'] is None: return jsonify({"error": "모델 학습을 먼저 진행해주세요."}), 400
    data = request.get_json()
    eval_simulation_time = data.get('simulation_time', 100)
    gml_path = os.path.join(TOPOLOGY_DIR, f"{data.get('topology', 'GRID8x8')}.gml")
    G = nx.read_gml(gml_path, label='id', destringizer=int)
    nodes_list = list(G.nodes())
    
    eval_event_path = generate_and_save_events(nodes_list, total_time=eval_simulation_time, interval=data.get('event_interval', 5), filename="evaluation_events.json", seed=42)
    with open(eval_event_path, 'r') as f: eval_events = json.load(f)
    
    packet_defs = []
    start_node, end_node = 0, max(nodes_list)
    for _ in range(data.get('num_packets', 100)):
        interval = np.random.exponential(eval_simulation_time / data.get('num_packets', 100))
        src, dest = (start_node, end_node) if np.random.rand() > 0.5 else (end_node, start_node)
        packet_defs.append({'source': src, 'dest': dest, 'interval': interval})

    def _run_eval(protocol, policy=None):
        env = simpy.Environment()
        simulator = NetworkSimulator(env, G, protocol, rl_preset=g_trained_model['rl_preset'], events=eval_events, is_eval=True, total_sim_time=eval_simulation_time, pretrained_policy=policy)
        for p_def in packet_defs: env.process(simulator.packet_generator(1, p_def['source'], p_def['dest'], p_def['interval']))
        env.run(until=eval_simulation_time)
        return simulator.calculate_metrics(), simulator.edge_usage

    fdppo_metrics, fdppo_edge_usage = _run_eval('fdppo', policy=g_trained_model['policy_state_dict'])
    ospf_metrics, ospf_edge_usage = _run_eval('ospf')
    
    fdppo_edge_usage_json = {str(k): v for k, v in fdppo_edge_usage.items()}
    ospf_edge_usage_json = {str(k): v for k, v in ospf_edge_usage.items()}

    rl_preset = g_trained_model.get('rl_preset', 'balanced-performance')
    preset_explanations = {
        'energy-saver': "FDPPO는 '자원 제약(Energy Saver)' 프리셋으로 학습되어 에너지 효율을 최우선으로 고려했습니다. 이로 인해 OSPF의 최단 경로보다 더 긴 경로를 선택하는 경향이 있어 지연 시간은 다소 높게 나올 수 있지만, 전송 신뢰도(PDR)는 더 안정적일 수 있습니다.",
        'low-latency': "FDPPO는 '실시간성(Low Latency)' 프리셋으로 학습되어 패킷 지연 시간을 최소화하는 것을 목표로 삼았습니다. 따라서 OSPF와 유사하거나 더 나은 지연 시간을 보여주며, 동시에 동적 장애 상황에 대한 대처 능력 덕분에 높은 전송 신뢰도(PDR)를 유지하려 합니다.",
        'high-resilience': "FDPPO는 '장애 복원력(High Resilience)' 프리셋으로 학습되어 전송 신뢰도(PDR)를 극대화하는 데 초점을 맞췄습니다. 이를 위해 다소 긴 경로를 택하더라도 가장 안정적인 경로를 선택하므로, OSPF 대비 월등히 높은 PDR을 보일 수 있으나 지연 시간은 일부 희생될 수 있습니다.",
        'balanced-performance': "FDPPO는 '일반 환경(Balanced)' 프리셋으로 학습되어 신뢰도, 지연시간, 효율 등 여러 지표를 균형 있게 고려했습니다. 따라서 전반적인 면에서 OSPF보다 안정적이거나 유사한 성능을 보이는 것을 목표로 합니다."
    }
    summary_explanation = preset_explanations.get(rl_preset, "FDPPO는 주어진 학습 목표에 따라 OSPF와 다른 경로를 선택하여 동적인 네트워크 환경에 대처합니다.")

    summary_explanation += "<br><br><hr><b>참고: 주요 성능 지표 산출식</b>"
    for key, val in METRIC_EXPLANATIONS.items():
        summary_explanation += f"<br><b>- {val['title']}:</b> {val['formula']}"

    return jsonify({
        'FDPPO': {'final': fdppo_metrics, 'edge_usage': fdppo_edge_usage_json},
        'OSPF': {'final': ospf_metrics, 'edge_usage': ospf_edge_usage_json},
        'explanations': METRIC_EXPLANATIONS,
        'summary': summary_explanation
    })

def open_browser():
    webbrowser.open_new("http://127.0.0.1:5000")

if __name__ == '__main__':
    if os.environ.get('WERKZEUG_RUN_MAIN') != 'true':
        Timer(1, open_browser).start()
    app.run(port=5000, debug=True, use_reloader=False)
