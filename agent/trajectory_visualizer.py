# agent/trajectory_visualizer.py
"""
Trajectory visualization for multi-agent system.
Generates a graph showing agent actions and inter-agent communication.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

try:
    import networkx as nx
    HAS_NETWORKX = True
except ImportError:
    HAS_NETWORKX = False


class TrajectoryVisualizer:
    """
    Visualizes agent trajectories and inter-agent communication as a graph.

    Each node represents an agent action/step.
    Edges represent communication between agents.
    """

    # Agent colors for visualization
    AGENT_COLORS = {
        "localizer": "#4CAF50",      # Green
        "patch_editor": "#2196F3",   # Blue
        "reproducer": "#FF9800",     # Orange
        "planner": "#9C27B0",        # Purple
        "self_planning": "#9C27B0",  # Purple (same as planner)
        "localizer_plan": "#81C784", # Light Green (plan for localizer)
        "patch_editor_plan": "#64B5F6",  # Light Blue (plan for patch_editor)
        "reproducer_plan": "#FFB74D",    # Light Orange (plan for reproducer)
        "feasibility": "#607D8B",    # Gray
        "validation": "#E91E63",     # Pink
    }

    def __init__(self, instance_id: str, log_dir: str = "logs"):
        self.instance_id = instance_id
        self.log_dir = Path(log_dir)
        self.logger = logging.getLogger(f"TrajectoryVisualizer.{instance_id}")

        # Data structures
        self.nodes: List[Dict[str, Any]] = []  # List of {id, agent, action, timestamp, details}
        self.edges: List[Dict[str, Any]] = []  # List of {from_id, to_id, message, timestamp}
        self.communications: List[Dict[str, Any]] = []  # Raw communication log

    def load_shared_context(self) -> Optional[Dict[str, Any]]:
        """Load the shared context file for this instance."""
        context_file = self.log_dir / f"{self.instance_id}_shared_context.json"
        if context_file.exists():
            try:
                with open(context_file, 'r') as f:
                    return json.load(f)
            except Exception as e:
                self.logger.warning(f"Failed to load shared context: {e}")
        return None

    def load_agent_trajectory(self, agent_name: str) -> List[Dict[str, Any]]:
        """Load trajectory file for a specific agent."""
        # Try different trajectory file patterns
        patterns = [
            self.log_dir / self.instance_id / f"{self.instance_id}_{agent_name}.traj.json",
            self.log_dir / f"{self.instance_id}_{agent_name}.traj.json",
        ]

        for traj_file in patterns:
            if traj_file.exists():
                try:
                    with open(traj_file, 'r') as f:
                        data = json.load(f)
                        return data.get("steps", [])
                except Exception as e:
                    self.logger.warning(f"Failed to load trajectory {traj_file}: {e}")

        return []

    def load_plans(self) -> List[Dict[str, Any]]:
        """Load plans from planner JSONL files (self_planning, planner, etc.)."""
        plans = []

        # Try different planner log patterns
        patterns = [
            self.log_dir / f"{self.instance_id}_self_planning.jsonl",
            self.log_dir / f"{self.instance_id}_planner.jsonl",
            self.log_dir / f"{self.instance_id}_planner_detailed.jsonl",
        ]

        for plan_file in patterns:
            if plan_file.exists():
                try:
                    with open(plan_file, 'r') as f:
                        for line in f:
                            if not line.strip():
                                continue
                            entry = json.loads(line)
                            if entry.get("type") == "plan":
                                plans.append({
                                    "timestamp": entry.get("timestamp"),
                                    "agent": entry.get("agent", "planner"),
                                    "plan": entry.get("plan", ""),
                                })
                except Exception as e:
                    self.logger.warning(f"Failed to load plans from {plan_file}: {e}")

        return plans

    def build_graph_data(self) -> Tuple[List[Dict], List[Dict]]:
        """
        Build graph nodes and edges from trajectories and communication logs.

        Returns:
            Tuple of (nodes, edges)
        """
        nodes = []
        edges = []
        node_id = 0

        # Load shared context for communication data
        context = self.load_shared_context()
        if not context:
            self.logger.warning("No shared context found")
            return nodes, edges

        # Extract communications
        communications = context.get("communication", [])

        # Build timeline of events from all sources
        events = []

        # ============================================================
        # Add plans as first events (from self_planning or planner)
        # ============================================================
        plans = self.load_plans()
        for plan_data in plans:
            plan_text = plan_data.get("plan", "")
            # Determine which agent this plan is for based on content
            plan_agent = "planner"
            if "Localizer Plan" in plan_text:
                plan_agent = "localizer_plan"
            elif "Patch Editor Plan" in plan_text:
                plan_agent = "patch_editor_plan"
            elif "Reproducer Plan" in plan_text:
                plan_agent = "reproducer_plan"

            # Extract first line as summary
            first_line = plan_text.split("\n")[0] if plan_text else "Plan generated"
            if len(first_line) > 60:
                first_line = first_line[:57] + "..."

            events.append({
                "agent": plan_agent,
                "action": first_line,
                "type": "plan",
                "timestamp": plan_data.get("timestamp"),
                "details": plan_text[:200] if plan_text else "",
            })

        # Add localizer events
        localizer_ctx = context.get("localizer", {})
        if localizer_ctx.get("status") != "not_started":
            # Add explored files as events
            for f in localizer_ctx.get("explored_files", []):
                events.append({
                    "agent": "localizer",
                    "action": f"Explored: {f}",
                    "type": "explore",
                    "timestamp": None,
                })
            # Add candidates
            for c in localizer_ctx.get("top_candidates", []):
                events.append({
                    "agent": "localizer",
                    "action": f"Found candidate: {c.get('file', '?')}",
                    "type": "finding",
                    "timestamp": c.get("timestamp"),
                    "details": c.get("rationale", "")[:100],
                })
            # Add final findings
            if localizer_ctx.get("findings"):
                events.append({
                    "agent": "localizer",
                    "action": "Completed localization",
                    "type": "complete",
                    "timestamp": None,
                    "details": localizer_ctx["findings"][:100],
                })

        # Add patch editor events
        patch_ctx = context.get("patch_editor", {})
        if patch_ctx.get("status") != "not_started":
            for m in patch_ctx.get("modified_files", []):
                events.append({
                    "agent": "patch_editor",
                    "action": f"Modified: {m.get('file', '?')}",
                    "type": "edit",
                    "timestamp": m.get("timestamp"),
                })
            for a in patch_ctx.get("attempts", []):
                status = "success" if a.get("success") else "failed"
                events.append({
                    "agent": "patch_editor",
                    "action": f"Edit attempt ({status}): {a.get('file', '?')}",
                    "type": "attempt",
                    "timestamp": a.get("timestamp"),
                })
            if patch_ctx.get("unified_diff"):
                events.append({
                    "agent": "patch_editor",
                    "action": "Generated unified diff",
                    "type": "complete",
                    "timestamp": None,
                })

        # Add reproducer events
        reproducer_ctx = context.get("reproducer", {})
        if reproducer_ctx.get("status") != "not_started":
            if reproducer_ctx.get("reproduction_script"):
                events.append({
                    "agent": "reproducer",
                    "action": "Created reproduction script",
                    "type": "script",
                    "timestamp": None,
                })
            if reproducer_ctx.get("reproduction_result"):
                events.append({
                    "agent": "reproducer",
                    "action": f"Result: {reproducer_ctx['reproduction_result']}",
                    "type": "result",
                    "timestamp": None,
                })

        # Add communication events
        for comm in communications:
            events.append({
                "agent": comm.get("from", "?"),
                "action": f"MSG to {comm.get('to', '?')}: {comm.get('message', '')[:50]}",
                "type": "communication",
                "timestamp": comm.get("timestamp"),
                "to_agent": comm.get("to"),
                "message": comm.get("message", ""),
            })

        # Sort events by timestamp (if available)
        def get_ts(e):
            ts = e.get("timestamp")
            if ts:
                try:
                    return datetime.fromisoformat(ts)
                except:
                    pass
            return datetime.min

        events.sort(key=get_ts)

        # Create nodes from events
        agent_last_node = {}  # Track last node for each agent

        for event in events:
            agent = event["agent"]
            node = {
                "id": node_id,
                "agent": agent,
                "action": event["action"],
                "type": event.get("type", "unknown"),
                "timestamp": event.get("timestamp"),
                "details": event.get("details", ""),
            }
            nodes.append(node)

            # Create edge from previous node of same agent (sequential flow)
            if agent in agent_last_node:
                edges.append({
                    "from_id": agent_last_node[agent],
                    "to_id": node_id,
                    "type": "sequence",
                    "label": "",
                })

            # Create communication edge if this is a message
            if event.get("type") == "communication":
                to_agent = event.get("to_agent", "")
                if to_agent and to_agent != "all" and to_agent in agent_last_node:
                    edges.append({
                        "from_id": node_id,
                        "to_id": agent_last_node[to_agent],
                        "type": "communication",
                        "label": event.get("message", "")[:30],
                    })
                elif to_agent == "all":
                    # Broadcast - create edges to all other agents
                    for other_agent, other_node in agent_last_node.items():
                        if other_agent != agent:
                            edges.append({
                                "from_id": node_id,
                                "to_id": other_node,
                                "type": "broadcast",
                                "label": event.get("message", "")[:30],
                            })

            agent_last_node[agent] = node_id
            node_id += 1

        self.nodes = nodes
        self.edges = edges
        return nodes, edges

    def generate_graph(self, output_path: Optional[str] = None) -> Optional[str]:
        """
        Generate and save the trajectory graph visualization.

        Args:
            output_path: Optional path for output file. If None, auto-generates.

        Returns:
            Path to generated graph file, or None if failed.
        """
        if not HAS_MATPLOTLIB or not HAS_NETWORKX:
            self.logger.warning("matplotlib or networkx not available, skipping graph generation")
            return self._generate_text_graph(output_path)

        nodes, edges = self.build_graph_data()

        if not nodes:
            self.logger.warning("No nodes to visualize")
            return None

        # Create directed graph
        G = nx.DiGraph()

        # Add nodes with attributes
        for node in nodes:
            G.add_node(
                node["id"],
                agent=node["agent"],
                action=node["action"],
                type=node["type"],
            )

        # Add edges
        for edge in edges:
            G.add_edge(
                edge["from_id"],
                edge["to_id"],
                type=edge["type"],
                label=edge.get("label", ""),
            )

        # Create figure
        fig, ax = plt.subplots(1, 1, figsize=(16, 12))

        # Use multipartite layout (agents as layers)
        # Group nodes by agent
        agent_nodes = {}
        for node in nodes:
            agent = node["agent"]
            if agent not in agent_nodes:
                agent_nodes[agent] = []
            agent_nodes[agent].append(node["id"])

        # Create positions - agents as columns, time as rows
        pos = {}
        agent_list = list(agent_nodes.keys())
        for agent_idx, agent in enumerate(agent_list):
            for node_idx, node_id in enumerate(agent_nodes[agent]):
                pos[node_id] = (agent_idx * 3, -node_idx * 1.5)

        # Draw nodes colored by agent
        for agent, color in self.AGENT_COLORS.items():
            if agent in agent_nodes:
                nx.draw_networkx_nodes(
                    G, pos,
                    nodelist=agent_nodes[agent],
                    node_color=color,
                    node_size=800,
                    alpha=0.8,
                    ax=ax,
                )

        # Draw sequence edges (within agent)
        seq_edges = [(e["from_id"], e["to_id"]) for e in edges if e["type"] == "sequence"]
        nx.draw_networkx_edges(
            G, pos,
            edgelist=seq_edges,
            edge_color="gray",
            style="solid",
            alpha=0.5,
            arrows=True,
            ax=ax,
        )

        # Draw communication edges
        comm_edges = [(e["from_id"], e["to_id"]) for e in edges if e["type"] in ("communication", "broadcast")]
        if comm_edges:
            nx.draw_networkx_edges(
                G, pos,
                edgelist=comm_edges,
                edge_color="red",
                style="dashed",
                alpha=0.7,
                arrows=True,
                connectionstyle="arc3,rad=0.2",
                ax=ax,
            )

        # Add labels (truncated action text)
        labels = {}
        for node in nodes:
            action = node["action"]
            if len(action) > 25:
                action = action[:22] + "..."
            labels[node["id"]] = f"{node['id']}: {action}"

        nx.draw_networkx_labels(
            G, pos,
            labels,
            font_size=7,
            ax=ax,
        )

        # Add edge labels for communication
        edge_labels = {}
        for edge in edges:
            if edge["type"] in ("communication", "broadcast") and edge.get("label"):
                key = (edge["from_id"], edge["to_id"])
                label = edge["label"]
                if len(label) > 20:
                    label = label[:17] + "..."
                edge_labels[key] = label

        if edge_labels:
            nx.draw_networkx_edge_labels(
                G, pos,
                edge_labels,
                font_size=6,
                font_color="red",
                ax=ax,
            )

        # Add legend
        legend_patches = []
        for agent, color in self.AGENT_COLORS.items():
            if agent in agent_nodes:
                legend_patches.append(mpatches.Patch(color=color, label=agent))
        legend_patches.append(mpatches.Patch(color="gray", label="Sequence"))
        legend_patches.append(mpatches.Patch(color="red", label="Communication"))
        ax.legend(handles=legend_patches, loc="upper right")

        # Title and layout
        ax.set_title(f"Agent Trajectory Graph: {self.instance_id}", fontsize=14, fontweight="bold")
        ax.axis("off")
        plt.tight_layout()

        # Save
        if output_path is None:
            output_path = self.log_dir / f"{self.instance_id}_trajectory_graph.png"
        else:
            output_path = Path(output_path)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()

        self.logger.info(f"[TrajectoryVisualizer] Graph saved to {output_path}")
        return str(output_path)

    def _generate_text_graph(self, output_path: Optional[str] = None) -> Optional[str]:
        """
        Generate a text-based graph representation when matplotlib is not available.
        """
        nodes, edges = self.build_graph_data()

        if not nodes:
            return None

        lines = [
            f"=" * 80,
            f"TRAJECTORY GRAPH: {self.instance_id}",
            f"=" * 80,
            "",
        ]

        # Group nodes by agent
        agent_nodes = {}
        for node in nodes:
            agent = node["agent"]
            if agent not in agent_nodes:
                agent_nodes[agent] = []
            agent_nodes[agent].append(node)

        # First show plans if present
        plan_agents = ["localizer_plan", "patch_editor_plan", "reproducer_plan"]
        has_plans = any(a in agent_nodes for a in plan_agents)
        if has_plans:
            lines.extend([
                "PLANS (Generated before execution):",
                "-" * 40,
            ])
            for plan_agent in plan_agents:
                if plan_agent in agent_nodes:
                    display_name = plan_agent.replace("_plan", "").upper() + " PLAN"
                    lines.append(f"\n[{display_name}]")
                    for node in agent_nodes[plan_agent]:
                        lines.append(f"  {node['id']:3d}. {node['action']}")
                        if node.get("details"):
                            # Show more of the plan details
                            details = node["details"].replace("\n", "\n       ")
                            lines.append(f"       {details}")
            lines.append("")

        lines.extend([
            "NODES (Agent Actions):",
            "-" * 40,
        ])

        for agent, agent_node_list in agent_nodes.items():
            # Skip plan agents - they were already shown above
            if agent in plan_agents:
                continue
            lines.append(f"\n[{agent.upper()}]")
            for node in agent_node_list:
                lines.append(f"  {node['id']:3d}. {node['action']}")
                if node.get("details"):
                    lines.append(f"       Details: {node['details'][:60]}...")

        # Communication edges
        comm_edges = [e for e in edges if e["type"] in ("communication", "broadcast")]
        if comm_edges:
            lines.extend([
                "",
                "COMMUNICATION EDGES:",
                "-" * 40,
            ])
            for edge in comm_edges:
                from_node = next((n for n in nodes if n["id"] == edge["from_id"]), None)
                to_node = next((n for n in nodes if n["id"] == edge["to_id"]), None)
                if from_node and to_node:
                    lines.append(
                        f"  [{from_node['agent']}:{edge['from_id']}] ---> [{to_node['agent']}:{edge['to_id']}]"
                    )
                    if edge.get("label"):
                        lines.append(f"    Message: {edge['label']}")

        lines.extend([
            "",
            f"Total nodes: {len(nodes)}",
            f"Total edges: {len(edges)}",
            f"Communication edges: {len(comm_edges)}",
            "=" * 80,
        ])

        content = "\n".join(lines)

        # Save
        if output_path is None:
            output_path = self.log_dir / f"{self.instance_id}_trajectory_graph.txt"
        else:
            output_path = Path(output_path)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            f.write(content)

        self.logger.info(f"[TrajectoryVisualizer] Text graph saved to {output_path}")
        return str(output_path)

    def generate_mermaid_graph(self, output_path: Optional[str] = None) -> Optional[str]:
        """
        Generate a Mermaid diagram that can be rendered in markdown viewers.
        """
        nodes, edges = self.build_graph_data()

        if not nodes:
            return None

        lines = [
            "```mermaid",
            "flowchart TD",
            "",
            "    %% Style definitions",
            "    classDef localizer fill:#4CAF50,color:white",
            "    classDef patch_editor fill:#2196F3,color:white",
            "    classDef reproducer fill:#FF9800,color:white",
            "    classDef localizer_plan fill:#81C784,color:black,stroke:#4CAF50,stroke-width:3px",
            "    classDef patch_editor_plan fill:#64B5F6,color:black,stroke:#2196F3,stroke-width:3px",
            "    classDef reproducer_plan fill:#FFB74D,color:black,stroke:#FF9800,stroke-width:3px",
            "    classDef comm stroke:#f00,stroke-width:2px,stroke-dasharray: 5 5",
            "",
            "    %% Nodes",
        ]

        # Add nodes
        for node in nodes:
            # Sanitize action text for mermaid
            action = node["action"].replace('"', "'").replace("\n", " ")
            if len(action) > 40:
                action = action[:37] + "..."
            lines.append(f'    {node["id"]}["{node["id"]}: {action}"]')

        lines.append("")
        lines.append("    %% Edges")

        # Add edges
        for edge in edges:
            if edge["type"] == "sequence":
                lines.append(f'    {edge["from_id"]} --> {edge["to_id"]}')
            elif edge["type"] in ("communication", "broadcast"):
                label = edge.get("label", "").replace('"', "'")[:20]
                lines.append(f'    {edge["from_id"]} -.->|"{label}"| {edge["to_id"]}')

        lines.append("")
        lines.append("    %% Apply styles")

        # Group nodes by agent and apply styles
        agent_nodes = {}
        for node in nodes:
            agent = node["agent"]
            if agent not in agent_nodes:
                agent_nodes[agent] = []
            agent_nodes[agent].append(str(node["id"]))

        for agent, node_ids in agent_nodes.items():
            if agent in ("localizer", "patch_editor", "reproducer", "localizer_plan", "patch_editor_plan", "reproducer_plan"):
                lines.append(f'    class {",".join(node_ids)} {agent}')

        lines.append("```")

        content = "\n".join(lines)

        # Save
        if output_path is None:
            output_path = self.log_dir / f"{self.instance_id}_trajectory_graph.md"
        else:
            output_path = Path(output_path)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            f.write(f"# Trajectory Graph: {self.instance_id}\n\n")
            f.write(content)
            f.write("\n\n## Legend\n")
            f.write("- **Green nodes**: Localizer agent\n")
            f.write("- **Blue nodes**: Patch Editor agent\n")
            f.write("- **Orange nodes**: Reproducer agent\n")
            f.write("- **Solid arrows**: Sequential flow within agent\n")
            f.write("- **Dashed red arrows**: Inter-agent communication\n")

        # Add legend with plan information
        with open(output_path, "a") as f:
            f.write("\n### Plan Nodes\n")
            f.write("- **Light Green (bordered)**: Localizer Plan\n")
            f.write("- **Light Blue (bordered)**: Patch Editor Plan\n")
            f.write("- **Light Orange (bordered)**: Reproducer Plan\n")

        self.logger.info(f"[TrajectoryVisualizer] Mermaid graph saved to {output_path}")
        return str(output_path)


def generate_trajectory_graph(instance_id: str, log_dir: str = "logs") -> Dict[str, Optional[str]]:
    """
    Convenience function to generate all trajectory graph formats.

    Args:
        instance_id: The instance ID
        log_dir: Directory containing logs and shared context

    Returns:
        Dict with paths to generated files (png, txt, md)
    """
    visualizer = TrajectoryVisualizer(instance_id, log_dir)

    results = {
        "png": None,
        "txt": None,
        "mermaid": None,
    }

    # Try to generate PNG graph (requires matplotlib + networkx)
    try:
        results["png"] = visualizer.generate_graph()
    except Exception as e:
        logging.warning(f"Failed to generate PNG graph: {e}")

    # Always generate text version as fallback
    try:
        results["txt"] = visualizer._generate_text_graph()
    except Exception as e:
        logging.warning(f"Failed to generate text graph: {e}")

    # Generate Mermaid diagram for markdown rendering
    try:
        results["mermaid"] = visualizer.generate_mermaid_graph()
    except Exception as e:
        logging.warning(f"Failed to generate Mermaid graph: {e}")

    return results
