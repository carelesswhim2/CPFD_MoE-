"""
Router statistics visualizer for MoE classifiers.
"""

import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


class RouterVisualizer:
    def __init__(self, stats_dir):
        """
        Initialize visualizer with statistics directory.

        Args:
            stats_dir (str): Directory containing router statistics files.
        """
        self.stats_dir = Path(stats_dir)

    def load_stats(self, task_id=None):
        """
        Load router statistics from files.

        Args:
            task_id (int, optional): Specific task ID to load. If None, load all tasks.

        Returns:
            dict: Dictionary containing loaded statistics.
        """
        stats = {'expert_load': [], 'class_expert': []}

        # Load CSV files
        if self.stats_dir.exists():
            # Load expert load files
            expert_load_files = list(self.stats_dir.glob('expert_load_task*.csv'))
            for file in expert_load_files:
                if task_id is None or f'task{task_id}' in file.stem:
                    df = pd.read_csv(file)
                    df['filename'] = file.name
                    stats['expert_load'].append(df)

            # Load class-expert distribution files
            class_expert_files = list(self.stats_dir.glob('class_expert_*.csv'))
            for file in class_expert_files:
                if task_id is None or f'task{task_id}' in file.stem:
                    df = pd.read_csv(file)
                    df['filename'] = file.name
                    stats['class_expert'].append(df)

            # Load JSON files if exists
            json_files = list(self.stats_dir.glob('router_stats_*.json'))
            for file in json_files:
                if task_id is None or f'task{task_id}' in file.stem:
                    with open(file, 'r') as f:
                        json_stats = json.load(f)
                        stats[f'json_{file.stem}'] = json_stats

        return stats

    def plot_expert_load_heatmap(self, save_path=None, figsize=(12, 8)):
        """
        Plot expert load heatmap across tasks.

        Args:
            save_path (str, optional): Path to save the plot. If None, display.
            figsize (tuple): Figure size.

        Returns:
            matplotlib.figure.Figure: The created figure.
        """
        stats = self.load_stats()

        if not stats['expert_load']:
            print("No expert load data found.")
            return None

        # Combine all expert load data
        all_data = pd.concat(stats['expert_load'], ignore_index=True)

        # Create pivot table: tasks x experts
        pivot_data = all_data.pivot_table(
            index='task',
            columns='expert',
            values='load',
            aggfunc='mean'
        )

        # Sort by task
        pivot_data = pivot_data.sort_index()

        # Create heatmap
        plt.figure(figsize=figsize)
        sns.heatmap(pivot_data.T, cmap='YlOrRd', annot=False, linewidths=0.5)
        plt.title('Expert Load Heatmap Across Tasks')
        plt.xlabel('Task')
        plt.ylabel('Expert')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Heatmap saved to {save_path}")

        return plt.gcf()

    def plot_expert_load_bar(self, task_id, save_path=None, figsize=(10, 6)):
        """
        Plot expert load bar chart for a specific task.

        Args:
            task_id (int): Task ID to plot.
            save_path (str, optional): Path to save the plot. If None, display.
            figsize (tuple): Figure size.

        Returns:
            matplotlib.figure.Figure: The created figure.
        """
        stats = self.load_stats(task_id=task_id)

        if not stats['expert_load']:
            print(f"No expert load data found for task {task_id}.")
            return None

        # Filter data for the specific task
        task_data = pd.concat(stats['expert_load'], ignore_index=True)
        task_data = task_data[task_data['task'] == task_id]

        if task_data.empty:
            print(f"No data for task {task_id}.")
            return None

        # Group by component and expert
        grouped = task_data.groupby(['component', 'expert'])['load'].mean().reset_index()

        # Create bar plot
        fig, axes = plt.subplots(1, 3, figsize=figsize, sharey=True)
        components = ['fc0', 'fc1', 'fc2']

        for idx, component in enumerate(components):
            ax = axes[idx]
            comp_data = grouped[grouped['component'] == component]

            if not comp_data.empty:
                ax.bar(comp_data['expert'], comp_data['load'], color='skyblue', edgecolor='black')
                ax.set_title(f'{component} Expert Load')
                ax.set_xlabel('Expert Index')
                if idx == 0:
                    ax.set_ylabel('Average Load')
                ax.set_xticks(range(len(comp_data)))
                ax.grid(axis='y', alpha=0.3)
            else:
                ax.text(0.5, 0.5, f'No data for {component}',
                       ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f'{component} (No data)')

        plt.suptitle(f'Expert Load Distribution - Task {task_id}')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Bar chart saved to {save_path}")

        return fig

    def plot_class_expert_heatmap(self, task_id, component='fc1', save_path=None, figsize=(10, 8)):
        """
        Plot class-expert heatmap for a specific task and component.

        Args:
            task_id (int): Task ID to plot.
            component (str): Component name ('fc0', 'fc1', or 'fc2').
            save_path (str, optional): Path to save the plot. If None, display.
            figsize (tuple): Figure size.

        Returns:
            matplotlib.figure.Figure: The created figure.
        """
        stats = self.load_stats(task_id=task_id)

        if not stats['class_expert']:
            print(f"No class-expert data found for task {task_id}.")
            return None

        # Find data for the specified component
        class_expert_data = None
        for df in stats['class_expert']:
            if component in df['component'].values:
                class_expert_data = df[df['component'] == component]
                break

        if class_expert_data is None or class_expert_data.empty:
            print(f"No class-expert data for component {component} in task {task_id}.")
            return None

        # Create pivot table: classes x experts
        pivot_data = class_expert_data.pivot_table(
            index='class',
            columns='expert',
            values='probability',
            aggfunc='mean'
        )

        # Sort classes
        pivot_data = pivot_data.sort_index()

        # Create heatmap
        plt.figure(figsize=figsize)
        sns.heatmap(pivot_data, cmap='Blues', annot=True, fmt='.3f',
                   linewidths=0.5, cbar_kws={'label': 'Selection Probability'})
        plt.title(f'Class-Expert Distribution - Task {task_id}, Component {component}')
        plt.xlabel('Expert Index')
        plt.ylabel('Class ID')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Class-expert heatmap saved to {save_path}")

        return plt.gcf()

    def generate_all_visualizations(self, output_dir='router_visualizations'):
        """
        Generate all available visualizations.

        Args:
            output_dir (str): Directory to save visualizations.

        Returns:
            list: Paths to saved visualization files.
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        saved_files = []

        # 1. Expert load heatmap (across all tasks)
        try:
            heatmap_path = output_path / 'expert_load_heatmap.png'
            fig = self.plot_expert_load_heatmap(save_path=str(heatmap_path))
            if fig is not None:
                saved_files.append(str(heatmap_path))
                plt.close(fig)
        except Exception as e:
            print(f"Error generating expert load heatmap: {e}")

        # 2. Expert load bar charts for each task
        stats = self.load_stats()
        if stats['expert_load']:
            all_tasks = pd.concat(stats['expert_load'], ignore_index=True)['task'].unique()
            for task_id in all_tasks:
                try:
                    bar_path = output_path / f'expert_load_task{task_id}.png'
                    fig = self.plot_expert_load_bar(task_id, save_path=str(bar_path))
                    if fig is not None:
                        saved_files.append(str(bar_path))
                        plt.close(fig)
                except Exception as e:
                    print(f"Error generating bar chart for task {task_id}: {e}")

        # 3. Class-expert heatmaps
        if stats['class_expert']:
            # Get unique task-component combinations
            for df in stats['class_expert']:
                for task_id in df['task'].unique():
                    for component in df['component'].unique():
                        try:
                            heatmap_path = output_path / f'class_expert_task{task_id}_{component}.png'
                            fig = self.plot_class_expert_heatmap(
                                task_id, component, save_path=str(heatmap_path)
                            )
                            if fig is not None:
                                saved_files.append(str(heatmap_path))
                                plt.close(fig)
                        except Exception as e:
                            print(f"Error generating class-expert heatmap for task {task_id}, component {component}: {e}")

        print(f"Generated {len(saved_files)} visualization files in {output_dir}")
        return saved_files


def main():
    """Command-line interface for router visualization."""
    import argparse

    parser = argparse.ArgumentParser(description='Visualize router statistics')
    parser.add_argument('--stats_dir', type=str, default='router_stats',
                       help='Directory containing router statistics files')
    parser.add_argument('--output_dir', type=str, default='router_visualizations',
                       help='Directory to save visualizations')
    parser.add_argument('--task_id', type=int, default=None,
                       help='Specific task ID to visualize (if None, visualize all)')
    parser.add_argument('--component', type=str, default='fc1',
                       choices=['fc0', 'fc1', 'fc2'],
                       help='Component to visualize for class-expert heatmap')

    args = parser.parse_args()

    visualizer = RouterVisualizer(args.stats_dir)

    # Check if stats directory exists
    if not Path(args.stats_dir).exists():
        print(f"Statistics directory '{args.stats_dir}' not found.")
        return

    # Generate visualizations
    if args.task_id is not None:
        # Generate specific task visualizations
        print(f"Generating visualizations for task {args.task_id}...")

        # Expert load bar chart
        bar_path = f'{args.output_dir}/expert_load_task{args.task_id}.png'
        os.makedirs(args.output_dir, exist_ok=True)
        fig = visualizer.plot_expert_load_bar(args.task_id, save_path=bar_path)
        if fig is not None:
            plt.close(fig)
            print(f"  - Saved expert load bar chart: {bar_path}")

        # Class-expert heatmap
        for comp in ['fc0', 'fc1', 'fc2']:
            heatmap_path = f'{args.output_dir}/class_expert_task{args.task_id}_{comp}.png'
            fig = visualizer.plot_class_expert_heatmap(
                args.task_id, comp, save_path=heatmap_path
            )
            if fig is not None:
                plt.close(fig)
                print(f"  - Saved class-expert heatmap for {comp}: {heatmap_path}")

    else:
        # Generate all visualizations
        print("Generating all visualizations...")
        saved_files = visualizer.generate_all_visualizations(args.output_dir)
        print(f"Generated {len(saved_files)} files in '{args.output_dir}'")


if __name__ == '__main__':
    main()