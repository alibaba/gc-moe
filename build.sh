# Change current directory into project root
original_dir=$(pwd)
script_dir=$(realpath "$(dirname "$0")")
cd "$script_dir"

# Remove previous build artifacts and build a wheel.
rm -rf build dist
rm -rf *.egg-info
python setup.py bdist_wheel

# Restore the original working directory.
cd "$original_dir"
