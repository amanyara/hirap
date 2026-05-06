pcp() {
    local src="$1"
    local dst="$2"
    local jobs="${3:-$(nproc)}"

    if [[ "$1" == "-h" || "$1" == "--help" ]]; then
        cat << HELP
并行复制工具 (带大小进度条)
用法: pcp <源目录> <目标目录> [并行数]

示例:
  pcp log backup        # 并行复制并显示大小进度
  pcp log backup 8      # 使用8个并行任务
HELP
        return 0
    fi

    if [[ -z "$src" || -z "$dst" ]]; then
        echo "用法: pcp <源目录> <目标目录> [并行数]"
        return 1
    fi

    if [[ ! -d "$src" ]]; then
        echo "错误: 源目录 '$src' 不存在"
        return 1
    fi

    mkdir -p "$dst"
    local abs_dst="$(realpath "$dst")"

    echo "分析源目录..."
    local total_size=$(du -sb "$src" | cut -f1)
    local total_files=$(find "$src" -type f | wc -l)
    local total_human=$(numfmt --to=iec-i --suffix=B $total_size)

    echo "源目录: $src"
    echo "目标目录: $dst"
    echo "总大小: $total_human"
    echo "文件数: $total_files"
    echo "并行数: $jobs"
    echo

    (
      cd "$src" || { echo "Error: Could not change to directory $src"; exit 1; }
      find . -type d -print0 | xargs -0 -P "$jobs" -I{} mkdir -p "$abs_dst/{}"
      find . \( -type f -o -type l \) -print0 \
        | xargs -0 -P "$jobs" -I{} rsync --relative -a {} "$abs_dst"
    )
    echo "复制完成！"
}

export -f pcp
