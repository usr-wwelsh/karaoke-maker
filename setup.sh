#!/bin/bash
# Setup script for Karaoke Maker

set -e

echo "========================================="
echo "Karaoke Maker - Setup Script"
echo "========================================="
echo ""

# Check Python version
echo "Checking Python version..."
if ! command -v python3 &> /dev/null; then
    echo "✗ python3 not found! Please install Python 3.8 or newer."
    exit 1
fi
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Found Python $python_version"
if ! python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)'; then
    echo "✗ Python 3.8 or newer is required."
    exit 1
fi
python_mm=$(python3 -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')

# Check if FFmpeg is installed
echo ""
echo "Checking for FFmpeg..."
if command -v ffmpeg &> /dev/null; then
    ffmpeg_version=$(ffmpeg -version 2>&1 | head -n1)
    echo "✓ $ffmpeg_version"
else
    echo "✗ FFmpeg not found!"
    echo ""
    echo "Please install FFmpeg:"
    echo "  Ubuntu/Debian: sudo apt install ffmpeg"
    echo "  Fedora: sudo dnf install ffmpeg"
    echo "  macOS: brew install ffmpeg"
    exit 1
fi

# Create virtual environment
echo ""
echo "Creating virtual environment..."

venv_is_valid() {
    [ -f "venv/bin/activate" ] && [ -x "venv/bin/python" ] \
        && venv/bin/python -m pip --version &> /dev/null
}

if [ -d "venv" ] && ! venv_is_valid; then
    # A previous run can leave a half-created venv behind (e.g. when the
    # python3-venv package was missing). Remove it so it can be rebuilt.
    echo "⚠ Existing virtual environment is incomplete or broken - recreating it"
    rm -rf venv
fi

if [ ! -d "venv" ]; then
    if ! python3 -c 'import ensurepip, venv' &> /dev/null; then
        echo "✗ Python's venv/ensurepip module is not available!"
        echo ""
        echo "Please install it:"
        echo "  Ubuntu/Debian: sudo apt install python${python_mm}-venv"
        echo "  Fedora: sudo dnf install python3"
        echo "Then re-run ./setup.sh"
        exit 1
    fi
    if ! python3 -m venv venv; then
        rm -rf venv
        echo "✗ Failed to create virtual environment"
        exit 1
    fi
    echo "✓ Virtual environment created"
else
    echo "✓ Virtual environment already exists"
fi

# Activate virtual environment
echo ""
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo ""
echo "Upgrading pip..."
python -m pip install --upgrade pip

# Install dependencies
echo ""
echo "Installing dependencies (this may take a while)..."
python -m pip install -r requirements.txt

# Create default background
echo ""
echo "Creating default background image..."
python3 create_default_background.py

# Create output directory
mkdir -p output

echo ""
echo "========================================="
echo "Running verification tests..."
echo "========================================="
python3 test_setup.py

echo ""
echo "========================================="
echo "Setup complete!"
echo "========================================="
echo ""
echo "To run the application:"
echo "  1. Activate virtual environment: source venv/bin/activate"
echo "  2. Run: python main.py"
echo ""
echo "Or simply run: ./run.sh"
echo ""
echo "Optional: For high-quality vocal separation,"
echo "install Demucs (requires system dependencies):"
echo "  Ubuntu/Debian: sudo apt install lame liblame-dev"
echo "  Fedora: sudo dnf install lame lame-devel"
echo "  macOS: brew install lame"
echo "  Then: pip install lameenc && pip install -U git+https://github.com/facebookresearch/demucs#egg=demucs"
echo ""
