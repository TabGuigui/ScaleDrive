from setuptools import setup

NAME = "vjepa2"
VERSION = "0.0.2"
DESCRIPTION = "PyTorch code and models for V-JEPA 2."


def get_requirements():
    with open("./requirements.txt") as reqsf:
        reqs = reqsf.readlines()
    return reqs


if __name__ == "__main__":
    setup(
        name=NAME,
        version=VERSION,
        description=DESCRIPTION,
        python_requires=">=3.11",
        install_requires=get_requirements(),
    )
