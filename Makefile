# Deploy PEDRI
#
# PEDRI is a pure Python package, no compilation is needed.
#
# The user may override any desired internal variable by redefining it via command-line:
#   make PYTHON=python3.12 [...]
#   make PIP=pip3.12 [...]
#
# Ricard Montalà 2026

# Include user-defined build configuration file
include options.cfg


# One rule to deploy them all
#
all: install
	@echo ""
	@echo "PEDRI deployed successfully"


# Python
#
requirements: requirements.txt
	@${PIP} install -r $<

requirements_smartsim: requirements_smartsim.txt
	@${PIP} install -r $<

requirements_neuralfoil: requirements_neuralfoil.txt
	@${PIP} install -r $<

requirements_full: requirements requirements_smartsim requirements_neuralfoil


install: requirements
	@${PIP} install --no-deps --use-pep517 .

install_dev: requirements
	@${PIP} install --no-deps --use-pep517 -e .

package-build:
	@${PYTHON} -m build


# Clean
#
clean:
	-@find src -name "__pycache__" -type d -prune -exec rm -rf {} +
	-@find src -name "*.pyc" -delete

cleanall: clean
	-@rm -rf build dist src/*.egg-info

uninstall: cleanall uninstall_python

uninstall_python:
	@${PIP} uninstall pedri


.PHONY: all requirements requirements_smartsim requirements_neuralfoil requirements_full install install_dev package-build clean cleanall uninstall uninstall_python
