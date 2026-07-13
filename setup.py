from pathlib import Path

from setuptools import find_packages, setup

VERSION = "0.1.0"
DESCRIPTION = "GD2P: Learning Geometry-Aware Dexterous Nonprehensile Pushing and Pulling with Dexterous Hands"
this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text()

setup(
    name="gd2p",
    version=VERSION,
    author="Yunshuang Li",
    author_email="yunshuan@usc.edu",
    url="https://github.com/Li-Yunshuang/GD2P",
    description=DESCRIPTION,
    long_description=long_description,
    long_description_content_type="text/markdown",
    packages=find_packages(),
    install_requires=[],
    keywords=[
        "robotics",
        "dexterous manipulation",
        "nonprehensile",
        "pushing",
        "pulling",
        "diffusion model",
    ],
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.7",
        "Programming Language :: Python :: 3.8",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Operating System :: OS Independent",
    ],
)
