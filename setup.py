from setuptools import setup, find_packages

setup(
    name="null-swap",
    version="0.1.0",
    author="Pablo Neirz",
    description="Lightweight null-swap contrast library for feature importance",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.20.0",
        "scikit-learn>=1.0.0",
        "polars>=0.19.0",
        "joblib>=1.2.0",
    ],
    extras_require={
        "dev": ["pytest>=7.0", "pytest-cov>=4.0"],
        "lightgbm": ["lightgbm>=3.0.0"],
    },
)
