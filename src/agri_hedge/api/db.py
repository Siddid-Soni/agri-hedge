"""SQLAlchemy audit log of every quote (Postgres in Docker, SQLite fallback for dev/tests)."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime

from sqlalchemy import JSON, DateTime, Float, Integer, String, create_engine, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


class Base(DeclarativeBase):
    pass


class QuoteAudit(Base):
    __tablename__ = "quote_audit"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC), index=True)
    kind: Mapped[str] = mapped_column(String(16), default="quote")  # quote | stress
    commodity: Mapped[str] = mapped_column(String(32), index=True)
    tau: Mapped[int] = mapped_column(Integer)
    as_of: Mapped[str] = mapped_column(String(10))
    spot_price: Mapped[float] = mapped_column(Float)
    spoilage_rate: Mapped[float] = mapped_column(Float)
    ops_cost: Mapped[float] = mapped_column(Float)
    risk_budget: Mapped[float] = mapped_column(Float)
    guaranteed_price: Mapped[float] = mapped_column(Float)
    decision: Mapped[str] = mapped_column(String(16))
    acceptance_prob: Mapped[float] = mapped_column(Float)
    expected_profit: Mapped[float] = mapped_column(Float)
    cvar_95: Mapped[float] = mapped_column(Float)
    interval_lower: Mapped[float] = mapped_column(Float)
    interval_upper: Mapped[float] = mapped_column(Float)
    alpha_t: Mapped[float] = mapped_column(Float)
    request: Mapped[dict] = mapped_column(JSON)


class Database:
    def __init__(self, url: str):
        kwargs: dict = {"pool_pre_ping": True}
        if url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False}
        self.url = url
        self.engine: Engine = create_engine(url, **kwargs)
        self.SessionLocal = sessionmaker(bind=self.engine, expire_on_commit=False)

    def create_all(self) -> None:
        Base.metadata.create_all(self.engine)

    def session(self) -> Iterator[Session]:
        with self.SessionLocal() as s:
            yield s

    def ping(self) -> bool:
        try:
            with self.engine.connect() as conn:
                conn.exec_driver_sql("SELECT 1")
            return True
        except Exception:
            return False

    def log_quote(self, result: dict, request: dict, kind: str = "quote") -> QuoteAudit:
        row = QuoteAudit(
            kind=kind, commodity=result["commodity"], tau=result["tau"], as_of=result["as_of"],
            spot_price=result["spot_price"], spoilage_rate=result["spoilage_rate"],
            ops_cost=result["ops_cost"], risk_budget=result["risk_budget"],
            guaranteed_price=result["guaranteed_price"], decision=result["decision"],
            acceptance_prob=result["acceptance_prob"], expected_profit=result["expected_profit"],
            cvar_95=result["cvar_95"], interval_lower=result["interval"]["lower"],
            interval_upper=result["interval"]["upper"], alpha_t=result["interval"]["alpha_t"],
            request=request,
        )
        with self.SessionLocal() as s:
            s.add(row)
            s.commit()
            s.refresh(row)
        return row

    def list_quotes(self, limit: int = 50, commodity: str | None = None) -> list[QuoteAudit]:
        stmt = select(QuoteAudit).order_by(QuoteAudit.id.desc()).limit(limit)
        if commodity:
            stmt = stmt.where(QuoteAudit.commodity == commodity)
        with self.SessionLocal() as s:
            return list(s.scalars(stmt))
