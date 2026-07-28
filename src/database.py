from datetime import datetime

from sqlalchemy import (
    create_engine,
    Column,
    Integer,
    String,
    Float,
    DateTime,
)

from sqlalchemy.orm import (
    declarative_base,
    sessionmaker,
)

from src.config import DATABASE_URL


connect_args = {}

if DATABASE_URL.startswith("sqlite"):
    connect_args = {
        "check_same_thread": False
    }


engine = create_engine(
    DATABASE_URL,
    connect_args=connect_args,
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine,
)

Base = declarative_base()


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(
        Integer,
        primary_key=True,
        index=True,
    )

    filename = Column(
        String,
        nullable=False,
    )

    predicted_class = Column(
        String,
        nullable=False,
    )

    confidence = Column(
        Float,
        nullable=False,
    )

    created_at = Column(
        DateTime,
        default=datetime.utcnow,
    )


def init_db():
    """Create all database tables."""
    Base.metadata.create_all(
        bind=engine
    )


def save_prediction(
    filename,
    predicted_class,
    confidence,
):
    """Save prediction result to database."""

    db = SessionLocal()

    try:
        prediction = Prediction(
            filename=filename,
            predicted_class=predicted_class,
            confidence=confidence,
        )

        db.add(prediction)
        db.commit()
        db.refresh(prediction)

        return prediction

    finally:
        db.close()
