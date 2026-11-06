from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from odp.api.routers import catalog, collection, provider, record, schema, status, tag, token, vocabulary, submission, download, upload_job
from odp.config import config
from odp.db import Session
from odp.version import VERSION

app = FastAPI(
    title="ODP API",
    description="SAEON | Open Data Platform API",
    version=VERSION,
    root_path=config.ODP.API.PATH_PREFIX,
    docs_url='/swagger',
    redoc_url='/docs',
)

app.include_router(catalog.router, prefix='/catalog', tags=['Catalog'])
app.include_router(collection.router, prefix='/collection', tags=['Collection'])
app.include_router(provider.router, prefix='/provider', tags=['Provider'])
app.include_router(record.router, prefix='/record', tags=['Record'])
app.include_router(schema.router, prefix='/schema', tags=['Schema'])
app.include_router(status.router, prefix='/status', tags=['Status'])
app.include_router(tag.router, prefix='/tag', tags=['Tag'])
app.include_router(token.router, prefix='/token', tags=['Token'])
app.include_router(vocabulary.router, prefix='/vocabulary', tags=['Vocabulary'])
app.include_router(submission.router, prefix='/submission', tags=['Submission'])
app.include_router(upload_job.router, prefix='/upload_job', tags=['Upload Job'])
app.include_router(download.router, prefix='/download', tags=['Download'])

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.ODP.API.ALLOW_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware('http')
async def db_middleware(request: Request, call_next):
    try:
        response: Response = await call_next(request)
        if 200 <= response.status_code < 400:
            Session.commit()
        else:
            Session.rollback()
    finally:
        Session.remove()

    return response
