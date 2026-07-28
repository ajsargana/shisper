"""The schema warns a segment MEAN washes out localized deformation, which is why
max/p95 columns exist. Test those instead, and check the magnitudes are sane."""
import asyncio, sys
import numpy as np
sys.path.insert(0,"/srv/app")
from sqlalchemy import select
from app.db.models.corridor import Corridor, CorridorSegment
from app.db.models.insar import InSARDeformationMetric, InSARJob
from app.db.models.historical_events import HistoricalLandslideEvent
from app.db.session import get_sessionmaker
cols=[c.name for c in InSARDeformationMetric.__table__.columns]
print("metric columns:",cols)
async def m():
    sm=get_sessionmaker()
    async with sm() as db:
        ids=(await db.execute(select(CorridorSegment.aoi_id).join(Corridor,Corridor.id==CorridorSegment.corridor_id).where(Corridor.code=="thakot_dasu_kkh"))).scalars().all()
        evs=(await db.execute(select(HistoricalLandslideEvent.nearest_segment_aoi_id).where(HistoricalLandslideEvent.nearest_segment_aoi_id.in_(ids)).where(HistoricalLandslideEvent.event_date.isnot(None)))).all()
        rows=(await db.execute(select(InSARDeformationMetric).join(InSARJob,InSARJob.id==InSARDeformationMetric.insar_job_id).where(InSARDeformationMetric.aoi_id.in_(ids)).where(InSARJob.status=="processed"))).scalars().all()
    ev={e[0] for e in evs}
    cand=[c for c in cols if "displacement" in c or "p95" in c or "max" in c]
    print("candidate signal columns:",cand)
    from sklearn.metrics import roc_auc_score
    for c in cand:
        per={}
        for r in rows:
            v=getattr(r,c,None)
            if v is None: continue
            if r.coherence_mean is not None and r.coherence_mean<0.3: continue
            per.setdefault(r.aoi_id,[]).append(abs(v))
        if len(per)<20: continue
        a=[np.mean(v) for k,v in per.items() if k in ev]; b=[np.mean(v) for k,v in per.items() if k not in ev]
        if not a or not b: continue
        allv=[x for v in per.values() for x in v]
        print("  %-38s slide=%.3f other=%.3f  AUC=%.3f  (range %.3f..%.1f mm)"%(
            c,np.mean(a),np.mean(b),roc_auc_score([1]*len(a)+[0]*len(b),a+b),min(allv),max(allv)))
asyncio.run(m())
