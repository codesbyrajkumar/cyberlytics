
import threading

from fastapi import APIRouter, Depends, HTTPException, Query

from cyberlytics.database.dashboard_repository import (
    GraphRepository,
    DashboardRepository,
)

from .data_routes import encode_result


def build_dashboard_router(current_user, storage_root):

    router = APIRouter(
        prefix="/api/v1",
        dependencies=[Depends(current_user)],
    )

    repository = DashboardRepository(storage_root)

    graph = None
    lock = threading.RLock()

    def get_graph():

        nonlocal graph

        with lock:

            if graph is None:

                graph = GraphRepository(storage_root)

        return graph

    @router.get("/mitre/techniques")
    def techniques(
        query: str = Query(default="", max_length=160),
        limit: int = Query(default=30, ge=1, le=100),
        offset: int = Query(default=0, ge=0, le=100000),
    ):

        return encode_result(
            repository.mitre_search(query, limit, offset)
        )

    @router.get("/models/performance")
    def performance():

        return encode_result(repository.performance())

    @router.get("/graph/summary")
    def graph_summary():

        return get_graph().statistics()

    @router.get("/graph/search")
    def graph_search(
        query: str = Query(default="", max_length=160),
        limit: int = Query(default=20, ge=1, le=50),
    ):

        return {
            "nodes": get_graph().search(query, limit)
        }

    @router.get("/graph/neighborhood")
    def neighborhood(
        node_id: str = Query(max_length=256),
        limit: int = Query(default=40, ge=1, le=50),
    ):

        try:

            return get_graph().neighborhood(
                node_id, limit
            )

        except KeyError:

            raise HTTPException(
                status_code=404,
                detail="Graph node not found",
            )

    return router
