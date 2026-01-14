"""
Setup script for Deep Learning Autoencoders in Wireless Communication project.

This script verifies the environment and installs necessary dependencies.
"""

import sys
import subprocess
import importlib.util

def check_python_version():
    """Check if Python version is 3.10 or higher."""
    version = sys.version_info
    if version.major >= 3 and version.minor >= 10:
        print(f"✓ Python {version.major}.{version.minor}.{version.micro} detected")
        return True
    else:
        print(f"✗ Python 3.10+ required, but {version.major}.{version.minor} found")
        return False

def check_package(package_name):
    """Check if a package is installed."""
    spec = importlib.util.find_spec(package_name)
    return spec is not None

def install_requirements():
    """Install packages from requirements.txt."""
    print("\nInstalling requirements...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✓ Requirements installed successfully")
        return True
    except subprocess.CalledProcessError:
        print("✗ Failed to install requirements")
        return False

def verify_installation():
    """Verify that key packages are installed."""
    packages = {
        'torch': 'PyTorch',
        'numpy': 'NumPy',
        'scipy': 'SciPy',
        'matplotlib': 'Matplotlib',
        'jupyter': 'Jupyter'
    }
    
    print("\nVerifying installation:")
    all_installed = True
    
    for package, name in packages.items():
        if check_package(package):
            try:
                module = __import__(package)
                version = getattr(module, '__version__', 'unknown')
                print(f"✓ {name} ({version})")
            except:
                print(f"✓ {name}")
        else:
            print(f"✗ {name} not found")
            all_installed = False
    
    return all_installed

def check_gpu():
    """Check if CUDA/GPU is available."""
    try:
        import torch
        if torch.cuda.is_available():
            print(f"\n✓ CUDA available - GPU: {torch.cuda.get_device_name(0)}")
            print(f"  CUDA version: {torch.version.cuda}")
        else:
            print("\n⚠ CUDA not available - will use CPU")
            print("  For GPU acceleration, install CUDA-enabled PyTorch")
    except ImportError:
        print("\n⚠ PyTorch not installed yet")

def main():
    """Main setup function."""
    print("=" * 60)
    print("Deep Learning Autoencoders in Wireless Communication")
    print("Environment Setup")
    print("=" * 60)
    
    # Check Python version
    if not check_python_version():
        print("\nPlease upgrade to Python 3.10 or higher")
        return
    
    # Install requirements
    response = input("\nInstall requirements from requirements.txt? (y/n): ")
    if response.lower() == 'y':
        install_requirements()
    
    # Verify installation
    if verify_installation():
        print("\n✓ All required packages are installed")
    else:
        print("\n✗ Some packages are missing. Please run: pip install -r requirements.txt")
    
    # Check GPU
    check_gpu()
    
    print("\n" + "=" * 60)
    print("Setup complete!")
    print("\nNext steps:")
    print("1. Run: jupyter notebook autoencoder_wireless_communication.ipynb")
    print("2. Follow the notebook for step-by-step exploration")
    print("3. Refer to README.md for additional examples")
    print("=" * 60)

if __name__ == "__main__":
    main()
