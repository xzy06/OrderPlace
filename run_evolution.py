#!/usr/bin/env python
"""Run OrderPlace strategy discovery and optional EA refinement.

See README.md and docs/EXPERIMENTS.md for setup and complete commands.
For offline evaluation use --provider mock explicitly.
Original research implementation by Mo."""

from paths import add_path_arguments, configure_paths

import argparse
import os
import sys

from evolutionary_search import run_full_evolution, EvolutionarySearchManager
from llm_adapters import create_llm_adapter, get_mock_generator


def main():
    parser = argparse.ArgumentParser(
        description='进化搜索 - 自动优化排序策略',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    # 基本参数
    parser.add_argument('--dataset', type=str, default='adaptec1',
                        help='数据集名称 (default: adaptec1)')
    parser.add_argument('--save_dir', type=str, default='evolution_results',
                        help='结果保存目录 (default: evolution_results)')
    parser.add_argument('--stats_dir', type=str,
                        default='Supplementary_experiments_result',
                        help='实验统计数据保存目录 (default: Supplementary_experiments_result)')
    
    # LLM参数
    parser.add_argument('--provider', type=str, default='chatanywhere',
                        choices=['openai', 'anthropic', 'ollama', 'mock', 'chatanywhere'],
                        help='LLM提供商 (default: chatanywhere)')
    parser.add_argument('--model', type=str, default='claude-sonnet-4-5-20250929',
                        help='LLM模型名称')  # default='claude-sonnet-4-5-20250929' # gpt-4o deepseek-v3.2
    parser.add_argument('--temperature', type=float, default=0.7,
                        help='LLM温度 (default: 0.7)')
    
    # 进化参数
    parser.add_argument('--n_samples', type=int, default=30,
                        help='评估采样数 (default: 30)')
    parser.add_argument('--n_workers', type=int, default=8,
                        help='并行进程数 (default: 8)')
    parser.add_argument('--base_seed', type=int, default=42,
                        help='随机种子 (default: 42)')
    parser.add_argument('--n_generations', type=int, default=3,
                        help='进化代数 (default: 3)')
    parser.add_argument('--n_new_per_gen', type=int, default=4,
                        help='每代新个体数 (default: 4)')
    parser.add_argument('--top_k_evolve', type=int, default=3,
                        help='进化用Top-K (default: 5)')
    parser.add_argument('--top_k_ea', type=int, default=4,
                        help='EA优化用Top-K (default: 4)')
    
    # EA参数
    parser.add_argument('--ea_init_round', type=int, default=100,
                        help='EA初始化轮数 (default: 100)')
    parser.add_argument('--ea_stop_round', type=int, default=3000,
                        help='EA迭代轮数 (default: 3000)')
    
    # 超时参数
    parser.add_argument('--eval_timeout', type=int, default=1800,
                        help='单个策略评估超时时间（秒）(default: 1800, 即30分钟)')
    
    # 模式
    parser.add_argument('--demo', action='store_true',
                        help='演示模式（减少参数，快速测试）')
    parser.add_argument('--skip_ea', action='store_true',
                        help='跳过最终EA优化')
    parser.add_argument('--continue_from', type=str, default=None,
                        help='从已有种群文件继续')
    parser.add_argument('--ablation_no_history', action='store_true',
                        help='消融实验：不使用历史策略信息引导LLM生成')
    
    add_path_arguments(parser)
    args = parser.parse_args()
    configure_paths(args)
    
    # 创建LLM生成函数
    llm_generate_fn = None
    
    if args.provider == 'mock':
        print(">>> 使用模拟LLM")
        llm_generate_fn = get_mock_generator()
    elif args.provider == 'openai':
        model = args.model or 'gpt-4'
        print(f">>> 使用OpenAI: {model}")
        llm_generate_fn = create_llm_adapter(
            'openai', model=model, temperature=args.temperature
        )
    elif args.provider == 'anthropic':
        model = args.model or 'claude-3-sonnet-20240229'
        print(f">>> 使用Anthropic: {model}")
        llm_generate_fn = create_llm_adapter(
            'anthropic', model=model, temperature=args.temperature
        )
    elif args.provider == 'chatanywhere':
        model = args.model or 'gpt-4'
        print(f">>> 使用ChatAnywhere: {model}")
        llm_generate_fn = create_llm_adapter(
            'chatanywhere', model=model, temperature=args.temperature
        )
    elif args.provider == 'ollama':
        model = args.model or 'llama3'
        print(f">>> 使用Ollama: {model}")
        llm_generate_fn = create_llm_adapter(
            'ollama', model=model, temperature=args.temperature
        )
    
    # 演示模式参数调整
    if args.demo:
        print("\n" + "="*70)
        print("🎮 演示模式 - 使用减少的参数快速测试")
        print("="*70)
        
        args.n_samples = 30
        args.n_generations = 2
        args.n_new_per_gen = 2
        args.top_k_evolve = 3
        args.top_k_ea = 2
        args.ea_init_round = 30
        args.ea_stop_round = 100
    
    # 运行进化搜索
    if args.continue_from:
        # 从已有种群继续
        print(f"\n>>> 从已有种群继续: {args.continue_from}")
        
        from evolutionary_search import Population
        
        manager = EvolutionarySearchManager(
            dataset=args.dataset,
            n_samples=args.n_samples,
            n_workers=args.n_workers,
            base_seed=args.base_seed,
            save_dir=args.save_dir,
            llm_generate_fn=llm_generate_fn,
            eval_timeout=args.eval_timeout,
            ablation_no_history=args.ablation_no_history,
            stats_dir=args.stats_dir
        )
        
        # 加载已有种群
        manager.population = Population.load(args.continue_from)
        
        # 继续进化
        manager.run_evolution(
            n_generations=args.n_generations,
            n_new_per_gen=args.n_new_per_gen,
            top_k=args.top_k_evolve
        )
        
        if not args.skip_ea:
            manager.run_final_ea_optimization(
                top_k=args.top_k_ea,
                init_round=args.ea_init_round,
                stop_round=args.ea_stop_round
            )
    else:
        # 全新运行
        results = run_full_evolution(
            dataset=args.dataset,
            n_samples=args.n_samples,
            n_workers=args.n_workers,
            base_seed=args.base_seed,
            n_generations=args.n_generations,
            n_new_per_gen=args.n_new_per_gen,
            top_k_evolve=args.top_k_evolve,
            top_k_ea=0 if args.skip_ea else args.top_k_ea,
            ea_init_round=args.ea_init_round,
            ea_stop_round=args.ea_stop_round,
            llm_generate_fn=llm_generate_fn,
            save_dir=args.save_dir,
            eval_timeout=args.eval_timeout,
            ablation_no_history=args.ablation_no_history,
            stats_dir=args.stats_dir
        )
        
        # 最终输出
        if results:
            best_ind, best_hpwl = results[0]
            print(f"\n{'='*70}")
            print(f"🏆 最佳策略: {best_ind.name}")
            print(f"   EA HPWL: {best_hpwl:,.0f}")
            if not best_ind.is_builtin:
                print(f"   代码:\n{best_ind.code}")
            print(f"{'='*70}")


if __name__ == "__main__":
    main()
