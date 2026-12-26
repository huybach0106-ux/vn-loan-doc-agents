.PHONY: install data samples test lint eval-extraction eval-ablation eval-system api vision ui up clean

install:
	pip install -e ".[dev,vision,serve]"

data:
	python -m data_gen.build --out data/generated --n 100

samples:
	python -m data_gen.make_samples

test:
	pytest -q

lint:
	ruff check .

eval-extraction: data
	python -m evaluation.eval_extraction --backend tesseract

eval-ablation: data
	python -m evaluation.eval_extraction --backend tesseract --steps none
	python -m evaluation.eval_extraction --backend tesseract --steps upscale,denoise,deskew,clahe
	python -m evaluation.eval_extraction --backend tesseract --steps marks,upscale,denoise,clahe

eval-system: data
	python -m evaluation.eval_system --archs plan_execute,supervisor,single

vision:
	OCR_BACKEND=tesseract uvicorn vision_service.app:app --port 8001

api:
	uvicorn loanagents.api:app --reload --port 8080

ui:
	python ui/officer_app.py

up:
	docker compose up --build

clean:
	rm -rf data/generated results .pytest_cache .ruff_cache
