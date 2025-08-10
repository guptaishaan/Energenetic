from setuptools import setup, find_packages

setup(
    name="mdm-vee-agent",
    version="0.1.0",
    description="MDM VEE Exception Auto-Resolver Agent",
    author="MDM VEE Agent Contributors",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "pandas>=2.2",
        "numpy>=1.26",
        "scikit-learn>=1.4",
        "statsmodels>=0.14",
        "matplotlib>=3.8",
        "streamlit>=1.36",
        "pydantic>=2.7",
        "pyyaml>=6.0",
    ],
    extras_require={
        "dev": [
            "pytest>=8.0",
            "ruff>=0.5",
            "black>=24.4",
        ],
    },
) 