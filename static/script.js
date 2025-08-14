document.addEventListener('DOMContentLoaded', function() {
    const topologySelect = document.getElementById('topology-select');
    const networkCanvas = document.getElementById('network-canvas');
    const topologyPreviewCanvas = document.getElementById('topology-preview-canvas');
    const simulateBtn = document.getElementById('simulate-btn');
    const routingProtocolRadios = document.querySelectorAll('input[name="routing-protocol"]');
    const rlPresetsDiv = document.getElementById('rl-presets');
    const rlPresetSelect = document.getElementById('rl-preset-select');
    const numPacketsInput = document.getElementById('num-packets');
    const simulationTimeInput = document.getElementById('simulation-time');
    const packetIntervalInput = document.getElementById('packet-interval');
    const defaultNodeCapacityInput = document.getElementById('default-node-capacity');
    const defaultLinkDelayInput = document.getElementById('default-link-delay');
    const weightD = document.getElementById('weight-d');
    const weightInvDelta = document.getElementById('weight-inv-delta');
    const weightE = document.getElementById('weight-e');
    const throughputVal = document.getElementById('throughput-val');
    const delayVal = document.getElementById('delay-val');
    const packetLossVal = document.getElementById('packet-loss-val');

    let resultsChart = null; // Chart.js instance

    let network = null;
    let previewNetwork = null; // For topology preview

    const rlPresetWeights = {
        'fast-learner': { D: 0.6, invDelta: 0.3, E: -0.1 }, // 빠른 학습 (로컬 독립 환경)
        'balanced-explorer': { D: 0.4, invDelta: 0.5, E: -0.1 }, // 균형 탐험 (토폴로지 급변 환경)
        'cautious-optimizer': { D: 0.3, invDelta: 0.2, E: -0.5 }, // 신중한 최적화 (자원 제약 환경)
    };

    function updateRewardWeightsDisplay() {
        const selectedPreset = rlPresetSelect.value;
        const weights = rlPresetWeights[selectedPreset];
        if (weights) {
            weightD.textContent = weights.D.toFixed(1);
            weightInvDelta.textContent = weights.invDelta.toFixed(1);
            weightE.textContent = weights.E.toFixed(1);
        }
    }

    // Function to fetch and populate topologies
    async function fetchTopologies() {
        console.log("Fetching topologies...");
        try {
            const response = await fetch('/topologies');
            const topologies = await response.json();
            console.log("Topologies fetched:", topologies);
            console.log("Populating topology select dropdown...");
            topologySelect.innerHTML = ''; // Clear existing options
            topologies.forEach(topo => {
                const option = document.createElement('option');
                option.value = topo;
                option.textContent = topo.toUpperCase();
                topologySelect.appendChild(option);
                console.log(`Added option: ${topo}`);
            });
            console.log("Dropdown populated. Current value:", topologySelect.value);
            if (topologies.length > 0) {
                topologySelect.value = topologies[0];
                fetchTopologyData(topologies[0]); // Explicitly call for initial load
            }
        } catch (error) {
            console.error('Error fetching topologies:', error);
        }
    }

    // Function to fetch and display selected topology
    async function fetchTopologyData(topologyName) {
        console.log("Fetching topology data for:", topologyName);
        try {
            const response = await fetch(`/topology/${topologyName}`);
            const data = await response.json();
            console.log("Topology data received:", data);

            // Determine source and destination nodes for coloring
            const nodesList = data.nodes.map(node => node.id);
            const sourceNodeId = nodesList.length > 0 ? nodesList[0] : null;
            const destinationNodeId = nodesList.length > 1 ? nodesList[nodesList.length - 1] : null;

            currentNodes = data.nodes.map(node => {
                let color = '#97C2E4'; // Default color
                if (node.id === sourceNodeId) {
                    color = '#FF0000'; // Red for source
                } else if (node.id === destinationNodeId) {
                    color = '#00FF00'; // Green for destination
                }
                return {
                    id: node.id,
                    label: node.label || `Node ${node.id}`,
                    color: color,
                };
            });
            currentEdges = data.links.map(edge => ({
                from: edge.source,
                to: edge.target,
            }));

            const visData = {
                nodes: new vis.DataSet(currentNodes),
                edges: new vis.DataSet(currentEdges)
            };

            const options = {
                physics: { enabled: true },
                edges: { smooth: false },
                interaction: { hover: true },
                nodes: { shape: 'dot', size: 15, font: { size: 12 } }
            };

            // Main network canvas (removed from here)

            // Topology preview canvas
            const previewOptions = {
                physics: { enabled: true, stabilization: { iterations: 100 } }, // Faster stabilization for preview
                edges: { smooth: false },
                interaction: { zoomView: false, dragView: false }, // Disable interaction for preview
                nodes: { shape: 'dot', size: 5, font: { size: 8 } }, // Smaller nodes for preview
            };
            if (previewNetwork) {
                previewNetwork.destroy();
            }
            setTimeout(() => {
                previewNetwork = new vis.Network(topologyPreviewCanvas, visData, previewOptions);
            }, 0);

        } catch (error) {
            console.error('Error fetching topology data:', error);
        }
    }

    // Event Listeners
    topologySelect.addEventListener('change', (event) => {
        fetchTopologyData(event.target.value);
    });

    routingProtocolRadios.forEach(radio => {
        radio.addEventListener('change', (event) => {
            if (event.target.value === 'rl') {
                rlPresetsDiv.classList.remove('d-none');
                updateRewardWeightsDisplay(); // Show initial weights
            } else {
                rlPresetsDiv.classList.add('d-none');
            }
        });
    });

    rlPresetSelect.addEventListener('change', updateRewardWeightsDisplay);

    simulateBtn.addEventListener('click', async () => {
        const selectedProtocol = document.querySelector('input[name="routing-protocol"]:checked').value;
        const simulationSettings = {
            topology: topologySelect.value,
            protocol: selectedProtocol,
            num_packets: parseInt(numPacketsInput.value, 10),
            simulation_time: parseInt(simulationTimeInput.value, 10),
            packet_interval: parseFloat(packetIntervalInput.value),
            default_node_capacity: parseInt(defaultNodeCapacityInput.value, 10),
            default_link_delay: parseFloat(defaultLinkDelayInput.value),
        };

        if (selectedProtocol === 'rl') {
            simulationSettings.rl_preset = rlPresetSelect.value;
        }

        try {
            const response = await fetch('/simulate', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(simulationSettings),
            });
            const result = await response.json();

            // Update numerical results
            throughputVal.textContent = result.throughput !== undefined ? result.throughput.toFixed(2) : '-';
            delayVal.textContent = result.delay !== undefined ? result.delay.toFixed(2) : '-';
            packetLossVal.textContent = result.packet_loss !== undefined ? result.packet_loss.toFixed(2) : '-';

            // Update Chart.js
            if (resultsChart) {
                resultsChart.destroy(); // Destroy previous chart instance
            }

            const ctx = document.getElementById('resultsChart').getContext('2d');
            resultsChart = new Chart(ctx, {
                type: 'bar',
                data: {
                    labels: ['처리율', '지연 시간', '패킷 손실률'],
                    datasets: [{
                        label: '시뮬레이션 결과',
                        data: [
                            result.throughput !== undefined ? result.throughput : 0,
                            result.delay !== undefined ? result.delay : 0,
                            result.packet_loss !== undefined ? result.packet_loss : 0
                        ],
                        backgroundColor: [
                            'rgba(75, 192, 192, 0.6)',
                            'rgba(255, 99, 132, 0.6)',
                            'rgba(255, 206, 86, 0.6)'
                        ],
                        borderColor: [
                            'rgba(75, 192, 192, 1)',
                            'rgba(255, 99, 132, 1)',
                            'rgba(255, 206, 86, 1)'
                        ],
                        borderWidth: 1
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    scales: {
                        y: {
                            beginAtZero: true
                        }
                    }
                }
            });

        } catch (error) {
            console.error('Error during simulation:', error);
            alert('Simulation failed. Check console for details.');
        }
    });

    // Initial fetch
    fetchTopologies();
    updateRewardWeightsDisplay(); // Display initial weights on load
});