"""Seed MongoDB with breed data from knowledge/breeds.json.

Usage:
    python scripts/seed_breeds.py              # dry-run (print what would happen)
    python scripts/seed_breeds.py --apply       # actually insert into MongoDB

Requires MONGODB_URI to be set in .env or environment.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from motor.motor_asyncio import AsyncIOMotorClient

from app.core.config import settings
from app.database.collections import BREEDS, INDEX_DEFINITIONS


BREEDS_PATH = Path(__file__).resolve().parent.parent / "knowledge" / "breeds.json"


def load_breeds() -> list[dict]:
    with open(BREEDS_PATH) as f:
        return json.load(f)


async def seed_dry_run() -> None:
    breeds = load_breeds()
    total = len(breeds)
    cats = sum(1 for b in breeds if b["species"] == "cat")
    dogs = total - cats
    print(f"[DRY-RUN] Would insert {total} breeds ({cats} cats, {dogs} dogs)")
    for b in breeds:
        print(f"  - {b['name']} ({b['species']})")


async def seed_apply() -> int:
    uri = settings.MONGODB_URI
    if not uri:
        print("ERROR: MONGODB_URI not set. Set it in .env or environment.")
        return 1

    client = AsyncIOMotorClient(uri)
    db = client[settings.MONGODB_DB_NAME]
    collection = db[BREEDS]

    breeds = load_breeds()

    # Ensure indexes
    for index_def in INDEX_DEFINITIONS.get(BREEDS, []):
        keys = index_def.pop("keys")
        await collection.create_index(keys, **index_def)

    # Upsert each breed by name
    inserted = 0
    updated = 0
    for breed in breeds:
        result = await collection.replace_one(
            {"name": breed["name"]},
            breed,
            upsert=True,
        )
        if result.upserted_id:
            inserted += 1
        else:
            updated += 1

    await client.close()

    cats = sum(1 for b in breeds if b["species"] == "cat")
    dogs = len(breeds) - cats
    print(f"DONE — {inserted} inserted, {updated} updated ({cats} cats, {dogs} dogs)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Seed MongoDB with breed data")
    parser.add_argument("--apply", action="store_true", help="Actually insert into MongoDB")
    args = parser.parse_args()

    if args.apply:
        return asyncio.run(seed_apply())
    else:
        return asyncio.run(seed_dry_run())


if __name__ == "__main__":
    sys.exit(main())
