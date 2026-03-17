"""Shared fixtures for claude-history tests.

Generates synthetic conversation/project/user data so integration tests
are self-contained and don't depend on any personal data export.
"""

from __future__ import annotations

import asyncio
import json
import uuid as _uuid_mod
from pathlib import Path

import pytest
import pytest_asyncio

from claude_history.db import get_db
from claude_history.ingest import ingest


# ---------------------------------------------------------------------------
# Deterministic UUID helper
# ---------------------------------------------------------------------------

def _uuid(n: int) -> str:
    return str(_uuid_mod.UUID(int=n))


# ---------------------------------------------------------------------------
# Cohort UUID lists (exported for use in tests)
# ---------------------------------------------------------------------------

COHORT_A_UUIDS = [_uuid(1000 + i) for i in range(15)]  # web dev
COHORT_B_UUIDS = [_uuid(2000 + i) for i in range(15)]  # data / ML
COHORT_C_UUIDS = [_uuid(3000 + i) for i in range(15)]  # devops
COHORT_D_UUIDS = [_uuid(4000 + i) for i in range(15)]  # lifestyle


# ---------------------------------------------------------------------------
# Synthetic conversation content per cohort
# Each entry is (conversation_name, first_human_message).
# The vocabulary must be distinct per cohort so TF-IDF + KMeans clusters well.
# ---------------------------------------------------------------------------

_WEB_TOPICS = [
    ("REST API endpoint design",
     "I need to build REST API endpoints that return JSON responses for my web application server"),
    ("HTTP request handler",
     "How to handle HTTP GET and POST requests in a web server using Express framework"),
    ("API authentication setup",
     "Adding JWT authentication middleware to secure my REST API endpoints on the web server"),
    ("Web routing configuration",
     "Setting up URL routing for a web application with multiple REST API endpoints"),
    ("JSON response formatting",
     "Best practices for formatting JSON API responses with proper HTTP status codes in web services"),
    ("CORS API configuration",
     "Configuring CORS headers on my REST API server to allow cross-origin web requests"),
    ("API middleware pipeline",
     "Building middleware pipeline for REST API request validation in my web server"),
    ("API rate limiting",
     "Implementing rate limiting for REST API endpoints to protect web server resources"),
    ("RESTful service patterns",
     "Design patterns for RESTful web services with proper API endpoint structure and JSON payloads"),
    ("HTTP caching strategy",
     "Setting up HTTP caching headers for REST API responses in web application backend"),
    ("API error handling",
     "Standardizing error response format for REST API endpoints in web server framework"),
    ("Web server optimization",
     "Optimizing web server performance for handling concurrent REST API requests efficiently"),
    ("API versioning approach",
     "Implementing API versioning for REST endpoints in web application with backward compatibility"),
    ("API testing framework",
     "Setting up automated testing for REST API endpoints and web server integration"),
    ("API documentation tool",
     "Generating API documentation from REST endpoint definitions in web server framework"),
]

_DATA_TOPICS = [
    ("Neural network training",
     "I want to train a neural network model on my dataset using PyTorch with GPU acceleration"),
    ("Dataset preprocessing",
     "Building a data preprocessing pipeline for machine learning model training with large dataset"),
    ("Model evaluation metrics",
     "Which metrics to use for evaluating neural network model accuracy on test dataset"),
    ("Feature engineering ML",
     "Feature engineering techniques for improving machine learning model training performance"),
    ("GPU training optimization",
     "Optimizing neural network training on GPU with batch processing and mixed precision"),
    ("Deep learning architecture",
     "Designing neural network architecture for image classification model training on labeled dataset"),
    ("Training data augmentation",
     "Data augmentation techniques to improve neural network model training on small dataset"),
    ("Model inference speed",
     "Optimizing trained neural network model for fast inference on production dataset"),
    ("Hyperparameter tuning",
     "Systematic hyperparameter tuning for neural network model training with cross validation"),
    ("Network layer design",
     "Choosing neural network layer types and sizes for model training on tabular dataset"),
    ("Training convergence",
     "Debugging neural network training loss convergence issues on large dataset with GPU"),
    ("Model deployment pipeline",
     "Deploying trained machine learning model with preprocessing pipeline to production dataset"),
    ("Data normalization",
     "Data normalization and standardization techniques for neural network model training pipeline"),
    ("Batch size selection",
     "Selecting optimal batch size for neural network training on GPU with limited memory"),
    ("Model accuracy tuning",
     "Improving neural network model accuracy through training dataset and architecture changes"),
]

_OPS_TOPICS = [
    ("Docker deployment setup",
     "I need to deploy my application using Docker containers on a Kubernetes cluster"),
    ("CI/CD pipeline config",
     "Setting up CI/CD pipeline with automated testing and Docker container deployment"),
    ("Kubernetes management",
     "Managing Kubernetes cluster with autoscaling and load balancing for Docker containers"),
    ("Container orchestration",
     "Container orchestration strategy using Docker and Kubernetes for reliable deployment"),
    ("Infrastructure monitoring",
     "Setting up monitoring and alerting for Kubernetes cluster infrastructure and Docker containers"),
    ("Kubernetes autoscaling",
     "Configuring horizontal pod autoscaling in Kubernetes cluster for container workloads"),
    ("Docker image builds",
     "Optimizing Docker image build process for faster CI/CD pipeline and deployment"),
    ("Deployment rollbacks",
     "Implementing deployment rollback strategy in Kubernetes for Docker container releases"),
    ("Container registry setup",
     "Managing Docker container registry for Kubernetes cluster deployment pipeline"),
    ("Kubernetes networking",
     "Configuring Kubernetes pod networking and service mesh for container communication"),
    ("CI/CD testing stage",
     "Automating integration testing in CI/CD pipeline before Docker container deployment"),
    ("Docker compose setup",
     "Docker compose configuration for local development matching Kubernetes deployment environment"),
    ("Service mesh config",
     "Setting up service mesh in Kubernetes cluster for container to container communication"),
    ("Infrastructure as code",
     "Managing Kubernetes infrastructure as code with Terraform for container deployment"),
    ("Container security scan",
     "Security scanning for Docker containers in CI/CD pipeline before Kubernetes deployment"),
]

_MISC_TOPICS = [
    ("Weekend hiking plan",
     "Planning a weekend hiking trip to the mountains with camping gear and trail routes"),
    ("Homemade pasta recipe",
     "Recipe and technique for making homemade pasta from scratch with fresh ingredients"),
    ("Fitness workout plan",
     "Creating a weekly fitness workout routine plan for strength training and cardio"),
    ("Vacation travel itinerary",
     "Planning vacation travel itinerary with hotels flights and sightseeing activities"),
    ("Fiction book picks",
     "Recommend fiction books for summer reading with mystery thriller and adventure themes"),
    ("Garden maintenance tips",
     "Home garden maintenance tips for seasonal planting watering and vegetable growing"),
    ("Meal preparation ideas",
     "Budget friendly meal preparation ideas for healthy weekly cooking and recipe planning"),
    ("Running training schedule",
     "Training schedule for running a half marathon with weekly mileage buildup and recovery"),
    ("Photography composition",
     "Photography composition tips for landscape and nature outdoor shooting techniques"),
    ("Home renovation project",
     "Planning home renovation project for kitchen remodeling and bathroom upgrade estimate"),
    ("Grilling techniques",
     "Grilling technique and recipes for barbecue cooking with different meats and marinades"),
    ("Yoga stretching routine",
     "Daily yoga stretching routine for flexibility relaxation and mindfulness practice at home"),
    ("Camping trip checklist",
     "Weekend camping trip checklist with gear supplies food and outdoor activity planning"),
    ("Breakfast recipe ideas",
     "Healthy breakfast recipe ideas for quick morning meals smoothies and overnight oats"),
    ("Seasonal planting guide",
     "Seasonal gardening planting guide for flowers herbs vegetables and composting at home"),
]


# ---------------------------------------------------------------------------
# Data generation helpers
# ---------------------------------------------------------------------------

def _make_message(msg_id: int, sender: str, text: str, ts: str) -> dict:
    return {
        "uuid": _uuid(msg_id),
        "sender": sender,
        "created_at": ts,
        "content": [{"type": "text", "text": text}],
    }


def _make_conversation(conv_id: int, name: str, messages: list[dict], ts: str) -> dict:
    return {
        "uuid": _uuid(conv_id),
        "name": name,
        "created_at": ts,
        "updated_at": ts,
        "chat_messages": messages,
    }


def _generate_synthetic_data(data_dir: Path) -> None:
    """Write conversations.json, users.json, projects.json to *data_dir*."""
    msg_id = 10000
    all_conversations: list[dict] = []

    cohort_specs = [
        (1000, _WEB_TOPICS, "2025-06-"),
        (2000, _DATA_TOPICS, "2025-07-"),
        (3000, _OPS_TOPICS, "2025-08-"),
        (4000, _MISC_TOPICS, "2025-09-"),
    ]

    for base_id, topics, month_prefix in cohort_specs:
        for i, (name, human_text) in enumerate(topics):
            ts = f"{month_prefix}{i + 1:02d}T10:00:00Z"
            msgs = [
                _make_message(msg_id, "human", human_text, ts),
                _make_message(msg_id + 1, "assistant", f"Here is help with {name.lower()}.", ts),
            ]
            msg_id += 2
            all_conversations.append(_make_conversation(base_id + i, name, msgs, ts))

    # 4 empty conversations (no messages)
    for i in range(4):
        ts = f"2025-10-{i + 1:02d}T10:00:00Z"
        all_conversations.append(_make_conversation(5000 + i, "", [], ts))

    # --- User ---
    users = [
        {"uuid": _uuid(1), "full_name": "Test User", "email_address": "test@example.com"},
    ]

    # --- Projects ---
    user_uuid = _uuid(1)
    projects = [
        {
            "uuid": _uuid(100),
            "name": "webapi",
            "description": "REST API web server project",
            "is_private": False,
            "prompt_template": "",
            "created_at": "2025-01-01T00:00:00Z",
            "updated_at": "2025-01-01T00:00:00Z",
            "creator": {"uuid": user_uuid, "full_name": "Test User"},
            "docs": [
                {
                    "uuid": _uuid(200),
                    "filename": "api_design_guide.md",
                    "content": "REST API design guide for web server endpoints with HTTP methods and JSON responses",
                    "created_at": "2025-01-01T00:00:00Z",
                },
                {
                    "uuid": _uuid(201),
                    "filename": "authentication.md",
                    "content": "JWT authentication middleware for REST API endpoint security on web server",
                    "created_at": "2025-01-01T00:00:00Z",
                },
                {
                    "uuid": _uuid(202),
                    "filename": "cors_setup.txt",
                    "content": "CORS configuration for REST API cross-origin web requests and headers",
                    "created_at": "2025-01-01T00:00:00Z",
                },
                {
                    "uuid": _uuid(203),
                    "filename": "routing_patterns.md",
                    "content": "URL routing patterns for REST API endpoints in web application framework",
                    "created_at": "2025-01-01T00:00:00Z",
                },
            ],
        },
        {
            "uuid": _uuid(101),
            "name": "dataflow",
            "description": "Data pipeline and ML training project",
            "is_private": False,
            "prompt_template": "",
            "created_at": "2025-01-01T00:00:00Z",
            "updated_at": "2025-01-01T00:00:00Z",
            "creator": {"uuid": user_uuid, "full_name": "Test User"},
            "docs": [
                {
                    "uuid": _uuid(210),
                    "filename": "pipeline_architecture.md",
                    "content": "Data preprocessing pipeline architecture for machine learning model training",
                    "created_at": "2025-01-01T00:00:00Z",
                },
                {
                    "uuid": _uuid(211),
                    "filename": "training_guide.md",
                    "content": "Neural network model training guide with dataset preparation and GPU optimization",
                    "created_at": "2025-01-01T00:00:00Z",
                },
            ],
        },
        {
            "uuid": _uuid(102),
            "name": "gamedev",
            "description": "Game development project",
            "is_private": False,
            "prompt_template": "",
            "created_at": "2025-01-01T00:00:00Z",
            "updated_at": "2025-01-01T00:00:00Z",
            "creator": {"uuid": user_uuid, "full_name": "Test User"},
            "docs": [],
        },
        {
            "uuid": _uuid(103),
            "name": "devtools",
            "description": "Developer tools project",
            "is_private": False,
            "prompt_template": "",
            "created_at": "2025-01-01T00:00:00Z",
            "updated_at": "2025-01-01T00:00:00Z",
            "creator": {"uuid": user_uuid, "full_name": "Test User"},
            "docs": [
                {
                    "uuid": _uuid(220),
                    "filename": "setup_instructions.md",
                    "content": "Setup instructions for developer toolchain and IDE configuration",
                    "created_at": "2025-01-01T00:00:00Z",
                },
            ],
        },
    ]

    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "conversations.json").write_text(json.dumps(all_conversations))
    (data_dir / "users.json").write_text(json.dumps(users))
    (data_dir / "projects.json").write_text(json.dumps(projects))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def event_loop():
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest_asyncio.fixture(scope="session")
async def ingested_db(tmp_path_factory):
    """Generate synthetic data, run ingest, and return the DB path."""
    data_dir = tmp_path_factory.mktemp("data")
    _generate_synthetic_data(data_dir)

    db_dir = tmp_path_factory.mktemp("db")
    db_path = db_dir / "test_history.db"
    await ingest(str(data_dir), db_path=db_path)
    return db_path


async def get_topics_for_uuids(db_path: Path, uuids: list[str]) -> dict[str, str]:
    """Return {uuid: topic} for given conversation UUIDs."""
    db = await get_db(db_path)
    try:
        placeholders = ",".join("?" for _ in uuids)
        rows = await db.execute_fetchall(
            f"SELECT uuid, topic FROM conversations WHERE uuid IN ({placeholders})",
            uuids,
        )
        return {dict(r)["uuid"]: dict(r)["topic"] for r in rows}
    finally:
        await db.close()
