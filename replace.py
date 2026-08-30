import os
import shutil
import sys
import filecmp

def get_subdirectories(path):
    """获取指定路径下的所有子文件夹"""
    items = os.listdir(path)
    subdirectories = []
    
    for item in items:
        item_path = os.path.join(path, item)
        if os.path.isdir(item_path):
            subdirectories.append(item_path)
    
    return subdirectories

def copy_file_with_overwrite(source_folder, target_folder, filename, check=False):
    """
    将源文件夹中的指定文件复制到目标文件夹，覆盖同名文件
    
    参数:
        source_folder: 源文件夹路径
        target_folder: 目标文件夹路径
        filename: 要复制的文件名
    
    返回:
        bool: 复制是否成功
        str: 状态信息
    """
    # 构建完整的文件路径
    source_path = os.path.join(source_folder, filename)
    target_path = os.path.join(target_folder, filename)
    
    try:
        # 检查源文件是否存在
        if not os.path.exists(source_path):
            return False, f"源文件不存在: {source_path}"
        
        # 检查目标文件夹是否存在
        if not os.path.exists(target_folder):
            return False, f"目标文件夹不存在: {target_folder}"
        
        # 检查目标文件是否存在且内容是否相同
        if not os.path.exists(target_path):
            return False, f"目标文件不存在: {target_path}"
            
        if filecmp.cmp(source_path, target_path, shallow=False):
            return True, f"文件内容已相同，无需复制: {filename}"
        
        if check:
            return False, f"文件内容不同"
        else:
            # 执行复制操作
            shutil.copy2(source_path, target_path)
            
            # 再次验证复制后的文件内容是否一致
            if filecmp.cmp(source_path, target_path, shallow=False):
                return True, f"成功复制并验证文件: {source_path} -> {target_path}"
            else:
                return False, f"复制后文件内容不一致: {filename}"
        
    except Exception as e:
        return False, f"复制文件时出错: {e}"

def main():
    if len(sys.argv) != 3:
        print("用法: python copy_file.py <源文件夹> <目标文件夹>")
        return
    
    source_folder = sys.argv[1]
    target_folder = sys.argv[2]
    file_list = ["modeling_qwen2_5_vl.py", "processing_qwen2_5_vl_ts.py"]
    target_folder_list = get_subdirectories(target_folder) + [target_folder]
    print(target_folder_list, len(target_folder_list))
    CHECK = True
    
    for target_folder_item in target_folder_list:
        for filename in file_list:
            success, message = copy_file_with_overwrite(source_folder, target_folder_item, filename, check=CHECK)
            if not success:
                print(f"警告: 处理 {target_folder_item} {filename} 时出现问题")
                print(message)
                print("================")
                raise ValueError

if __name__ == "__main__":
    main()