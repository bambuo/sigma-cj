#!/bin/zsh
# ethXgb 运行入口：加载仓颉环境 + 指定 OpenSSL 3（stdx TLS 运行时 dlopen 需要）
source ~/.cangjie.env
export DYLD_LIBRARY_PATH=/opt/homebrew/opt/openssl@3/lib
cd "$(dirname "$0")"
cjpm run "$@"
