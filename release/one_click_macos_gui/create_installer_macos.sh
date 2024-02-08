#!bash

# Initial cleanup
rm -rf dist
rm -rf build
FILE=alphapeptseq.pkg
if test -f "$FILE"; then
  rm alphapeptseq.pkg
fi
cd ../..
rm -rf dist
rm -rf build

# Creating a conda environment
conda create -n alphapeptseqinstaller python=3.8 -y
conda activate alphapeptseqinstaller

# Creating the wheel
python setup.py sdist bdist_wheel

# Setting up the local package
cd release/one_click_macos_gui
pip install "../../dist/alphapeptseq-0.0.1-py3-none-any.whl[stable]"

# Creating the stand-alone pyinstaller folder
pip install pyinstaller==4.2
pyinstaller ../pyinstaller/alphapeptseq.spec -y
conda deactivate

# If needed, include additional source such as e.g.:
# cp ../../alphapeptseq/data/*.fasta dist/alphapeptseq/data

# Wrapping the pyinstaller folder in a .pkg package
mkdir -p dist/alphapeptseq/Contents/Resources
cp ../logos/alpha_logo.icns dist/alphapeptseq/Contents/Resources
mv dist/alphapeptseq_gui dist/alphapeptseq/Contents/MacOS
cp Info.plist dist/alphapeptseq/Contents
cp alphapeptseq_terminal dist/alphapeptseq/Contents/MacOS
cp ../../LICENSE.txt Resources/LICENSE.txt
cp ../logos/alpha_logo.png Resources/alpha_logo.png
chmod 777 scripts/*

pkgbuild --root dist/alphapeptseq --identifier de.mpg.biochem.alphapeptseq.app --version 0.0.1 --install-location /Applications/alphapeptseq.app --scripts scripts alphapeptseq.pkg
productbuild --distribution distribution.xml --resources Resources --package-path alphapeptseq.pkg dist/alphapeptseq_gui_installer_macos.pkg
