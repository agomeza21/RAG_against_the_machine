import fire


def hello(name: str = "mundo") -> None:
    print(f"Hola {name}")


if __name__ == "__main__":
    fire.Fire({"hello": hello})
