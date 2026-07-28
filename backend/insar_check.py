import asyncio, sys
sys.path.insert(0,"/srv/app")
from sqlalchemy import select, func
from app.db.models.aoi import AOI
from app.db.models.corridor import Corridor, CorridorSegment
from app.db.models.insar import InSARDeformationMetric, InSARJob
from app.db.session import get_sessionmaker

async def m():
    sm=get_sessionmaker()
    async with sm() as db:
        ids=(await db.execute(select(CorridorSegment.aoi_id).join(Corridor,Corridor.id==CorridorSegment.corridor_id).where(Corridor.code=="thakot_dasu_kkh"))).scalars().all()
        njob=(await db.execute(select(func.count()).select_from(InSARJob))).scalar_one()
        nproc=(await db.execute(select(func.count()).select_from(InSARJob).where(InSARJob.status=="processed"))).scalar_one()
        nmet=(await db.execute(select(func.count()).select_from(InSARDeformationMetric))).scalar_one()
        segs_with=(await db.execute(select(func.count(func.distinct(InSARDeformationMetric.aoi_id))).where(InSARDeformationMetric.aoi_id.in_(ids)))).scalar_one()
        print("corridor segments:",len(ids))
        print("InSAR jobs: %d (processed %d)"%(njob,nproc))
        print("InSAR deformation metrics rows:",nmet)
        print("corridor segments WITH >=1 metric: %d / %d = %.0f%%"%(segs_with,len(ids),100*segs_with/len(ids)))
asyncio.run(m())
