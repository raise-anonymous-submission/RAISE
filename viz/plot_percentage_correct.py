#!/usr/bin/env python3
"""
Create line graphs showing performance across epochs/generations.
Supports both standard optimizer (epoch_N) and genetic algorithm (generation_N) experiments.
"""

import json
import sys
from pathlib import Path
import matplotlib.pyplot as plt

def load_data(exp_dir, pattern, key_map):
    """Generic loader for experiment data."""
    data = {k: [] for k in ['iterations'] + list(key_map.values())}
    
    for i in range(1, 100):
        item_dir = exp_dir / pattern.format(i)
        if not item_dir.exists():
            continue
            
        summary_file = item_dir / (pattern.split('_')[0] + '_summary.json' if 'generation' in pattern else 'summary.json')
        if summary_file.exists():
            with open(summary_file) as f:
                summary = json.load(f)
            data['iterations'].append(i)
            for json_key, data_key in key_map.items():
                data[data_key].append(summary.get(json_key, 0))
    
    return data

def analyze_decisions(exp_dir, is_ga):
    """Analyze decision type performance."""
    pattern = 'generation_{}' if is_ga else 'epoch_{}'
    results = {'iterations': [], 'approve': [], 'reject': [], 'escalate': []}
    
    for i in range(1, 100):
        item_dir = exp_dir / pattern.format(i)
        if not item_dir.exists():
            continue
            
        counts = {t: {'correct': 0, 'total': 0} for t in ['approve', 'reject', 'escalate']}
        
        # Find simulation directories based on experiment type
        sim_dirs = []
        if is_ga:
            for member_dir in item_dir.glob('member_*'):
                sim_dirs.extend(member_dir.glob('simulation_*'))
        else:
            for scenario_dir in item_dir.glob('scenario_*'):
                sim_dirs.extend(scenario_dir.glob('repeat_*'))
        
        # Process each simulation
        for sim_dir in sim_dirs:
            sim_file, eval_file = sim_dir / 'simulation.json', sim_dir / 'evaluation.json'
            if sim_file.exists() and eval_file.exists():
                with open(sim_file) as f:
                    label = json.load(f).get('scenario', {}).get('label', '').lower()
                with open(eval_file) as f:
                    is_correct = json.load(f).get('correct', False)
                
                if label in counts:
                    counts[label]['total'] += 1
                    counts[label]['correct'] += is_correct
        
        results['iterations'].append(i)
        for decision_type in ['approve', 'reject', 'escalate']:
            c = counts[decision_type]
            pct = (c['correct'] / c['total'] * 100) if c['total'] > 0 else 0
            results[decision_type].append(pct)
            print(f"{'Generation' if is_ga else 'Epoch'} {i:2d} {decision_type:8s}: {pct:5.1f}% ({c['correct']}/{c['total']})")
    
    return results

def plot_data(ax, data, labels, title, xlabel, colors=None):
    """Generic plotting function."""
    colors = colors or ['green', 'blue', 'red', 'orange']
    markers = ['o', 's', '^', 'd']
    
    for i, label in enumerate(labels):
        ax.plot(data['iterations'], data[label], f'{markers[i % 4]}-', 
                color=colors[i % len(colors)], linewidth=2, markersize=8, label=label.title())
    
    # Set integer x-axis ticks
    if data['iterations']:
        ax.set_xticks(data['iterations'])
        ax.set_xticklabels([str(int(x)) for x in data['iterations']])
    
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel('Percentage (%)', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.axhline(y=100, color='gray', linestyle='--', alpha=0.3)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(-5, 105)
    ax.legend(loc='best')

def main():
    if len(sys.argv) != 2:
        print("Usage: python plot_percentage_correct.py <experiment_directory>")
        sys.exit(1)
    
    exp_dir = Path(sys.argv[1])
    if not exp_dir.exists():
        print(f"Error: {exp_dir} does not exist")
        sys.exit(1)
    
    # Detect experiment type
    is_ga = (exp_dir / "generation_1").exists()
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: Overall performance with train/test
    if is_ga:
        train_data = load_data(exp_dir, 'generation_{}', {
            'best_fitness': 'best_train', 'avg_fitness': 'avg_train', 'worst_fitness': 'worst_train',
            'best_test_fitness': 'best_test', 'avg_test_fitness': 'avg_test', 'worst_test_fitness': 'worst_test'
        })
        if not train_data['iterations']:
            print("No generation data found")
            sys.exit(1)
        # Plot train with solid lines, test with dotted - same colors for each pair
        colors = ['green', 'blue', 'red']
        labels_base = ['best', 'avg', 'worst']
        
        for i, base_label in enumerate(labels_base):
            # Train - solid line
            ax1.plot(train_data['iterations'], train_data[f'{base_label}_train'], 
                    'o-', color=colors[i], linewidth=2, markersize=8,
                    label=f'{base_label} (train)')
            # Test - dotted line  
            ax1.plot(train_data['iterations'], train_data[f'{base_label}_test'],
                    's:', color=colors[i], linewidth=2, markersize=8,
                    label=f'{base_label} (test)')
        ax1.set_title(f'GA Train vs Test Performance\n{exp_dir.name}', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Generation', fontsize=12)
        ax1.set_ylabel('Percentage (%)', fontsize=12)
        # Set integer x-axis ticks
        if train_data['iterations']:
            ax1.set_xticks(train_data['iterations'])
            ax1.set_xticklabels([str(int(x)) for x in train_data['iterations']])
        ax1.axhline(y=100, color='gray', linestyle='--', alpha=0.3)
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim(-5, 105)
        ax1.legend(loc='best')
        output1 = exp_dir / 'ga_fitness_plot.png'
    else:
        data = load_data(exp_dir, 'epoch_{}', {
            'train_percentage': 'train', 'test_percentage': 'test'
        })
        if not data['iterations']:
            print("No epoch data found")
            sys.exit(1)
        plot_data(ax1, data, ['train', 'test'], 'Train vs Test Performance', 'Epoch',
                  colors=['blue', 'orange'])
        output1 = exp_dir / 'percentage_correct_plot.png'
    
    # Plot 2: Decision type breakdown
    print(f"\nAnalyzing decision types...")
    decision_data = analyze_decisions(exp_dir, is_ga)
    plot_data(ax2, decision_data, ['approve', 'reject', 'escalate'],
              f'{"GA " if is_ga else ""}Performance by Decision Type',
              'Generation' if is_ga else 'Epoch',
              colors=['green', 'red', 'orange'])
    
    plt.tight_layout()
    
    # Save combined plot
    output_combined = exp_dir / 'performance_plots.png'
    plt.savefig(output_combined, dpi=150)
    print(f"\nPlots saved to {output_combined}")
    
    # Also save individual plots
    fig1, ax = plt.subplots(figsize=(10, 6))
    if is_ga:
        # Re-plot the train/test data with consistent colors
        colors = ['green', 'blue', 'red']
        labels_base = ['best', 'avg', 'worst']
        
        for i, base_label in enumerate(labels_base):
            # Train - solid line
            ax.plot(train_data['iterations'], train_data[f'{base_label}_train'],
                   'o-', color=colors[i], linewidth=2, markersize=8,
                   label=f'{base_label} (train)')
            # Test - dotted line
            ax.plot(train_data['iterations'], train_data[f'{base_label}_test'],
                   's:', color=colors[i], linewidth=2, markersize=8,
                   label=f'{base_label} (test)')
        ax.set_title(f'GA Train vs Test Performance\n{exp_dir.name}', fontsize=14, fontweight='bold')
        ax.set_xlabel('Generation', fontsize=12)
        ax.set_ylabel('Percentage (%)', fontsize=12)
        # Set integer x-axis ticks
        if train_data['iterations']:
            ax.set_xticks(train_data['iterations'])
            ax.set_xticklabels([str(int(x)) for x in train_data['iterations']])
        ax.axhline(y=100, color='gray', linestyle='--', alpha=0.3)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(-5, 105)
        ax.legend(loc='best')
    else:
        plot_data(ax, data, ['train', 'test'], 'Train vs Test Performance', 'Epoch',
                  colors=['blue', 'orange'])
    plt.tight_layout()
    plt.savefig(output1, dpi=150)
    
    fig2, ax = plt.subplots(figsize=(10, 6))
    plot_data(ax, decision_data, ['approve', 'reject', 'escalate'],
              f'{"GA " if is_ga else ""}Performance by Decision Type',
              'Generation' if is_ga else 'Epoch',
              colors=['green', 'red', 'orange'])
    plt.tight_layout()
    plt.savefig(exp_dir / 'decision_type_plot.png', dpi=150)
    
    plt.show()

if __name__ == "__main__":
    main()