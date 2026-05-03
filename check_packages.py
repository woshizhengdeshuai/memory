"""
检查依赖包是否已安装
"""

required_packages = {
    'gradio': 'gradio',
    'snownlp': 'snownlp',
    'chromadb': 'chromadb',
    'pandas': 'pandas',
    'numpy': 'numpy',
}

print("=" * 60)
print("检查依赖包安装情况")
print("=" * 60)

missing = []
installed = []

for display_name, package_name in required_packages.items():
    try:
        __import__(package_name)
        installed.append(display_name)
        print(f"✅ {display_name:15} - 已安装")
    except ImportError:
        missing.append(display_name)
        print(f"❌ {display_name:15} - 未安装")

print("\n" + "=" * 60)
print(f"已安装: {len(installed)}/{len(required_packages)}")
print(f"缺失: {len(missing)}/{len(required_packages)}")

if missing:
    print("\n需要安装以下包:")
    print(f"pip install {' '.join(missing)}")
else:
    print("\n🎉 所有依赖包都已安装，可以直接运行 python app.py")
print("=" * 60)
