.PHONY: up down build logs ps test lint migrate

up:
	docker compose up -d

down:
	docker compose down

build:
	docker compose build

logs:
	docker compose logs -f

ps:
	docker compose ps

test:
	docker compose exec backend pytest -m "not integration and not live"

test-integration:
	docker compose exec backend pytest -m integration

migrate:
	docker compose exec backend alembic upgrade head

migration:
	docker compose exec backend alembic revision --autogenerate -m "$(m)"
