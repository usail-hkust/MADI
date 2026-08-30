import argparse
import json
import random
import os

def sample_jsonl(input_file, output_file, sample_ratio):
    """
    从JSONL文件中随机采样指定比例的数据
    
    Args:
        input_file: 输入JSONL文件路径
        output_file: 输出JSONL文件路径
        sample_ratio: 采样比例，默认为1%
    """
    # 读取所有行
    with open(input_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    total_lines = len(lines)
    sample_size = max(1, int(total_lines * sample_ratio))  # 至少采样1条
    
    print(f"总数据量: {total_lines} 条")
    print(f"采样数量: {sample_size} 条")
    
    # 随机采样（不重复）
    sampled_indices = random.sample(range(total_lines), sample_size)
    sampled_lines = [lines[i] for i in sampled_indices]
    
    # 写入输出文件
    with open(output_file, 'w', encoding='utf-8') as f:
        f.writelines(sampled_lines)
    
    print(f"采样完成，结果已保存到: {output_file}")

def main():
    parser = argparse.ArgumentParser(description='从JSONL文件中随机采样1%的数据')
    parser.add_argument('input_file', type=str, help='输入JSONL文件路径')
    
    args = parser.parse_args()
    
    # 检查输入文件是否存在
    if not os.path.exists(args.input_file):
        print(f"错误: 文件 '{args.input_file}' 不存在")
        return
    sample_ratio = 0.05
    
    # 生成输出文件名
    if args.input_file.endswith('.jsonl'):
        output_file = args.input_file.replace('.jsonl', f'_sub{int(1 / sample_ratio)}.jsonl')
    else:
        output_file = args.input_file + f'_sub{int(1 / sample_ratio)}.jsonl'
    
    # 执行采样
    if not os.path.exists(output_file):
        sample_jsonl(args.input_file, output_file, sample_ratio)
    else:
        raise ValueError("Existing!")

if __name__ == '__main__':
    main()