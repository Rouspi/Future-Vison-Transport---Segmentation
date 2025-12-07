.PHONY: venv install train

venv:
	python -m venv .venv

install:
	. .venv/bin/activate && pip install --upgrade pip && pip install -r requirements.txt

train:
	. .venv/bin/activate && python -m src.train_cli --config configs/train_config.yaml
