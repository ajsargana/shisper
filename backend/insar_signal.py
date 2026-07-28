"""Does real InSAR deformation discriminate the segments that actually failed?

8,834 real metrics cover 104/104 corridor segments -- but the calibration set
had insar at 0% (HyP3 submission per training point was deliberately skipped),
so the model's insar weight was fitted on nothing. Test its value directly:
compare deformation at segments that hosted a real landslide vs those that did not.
"""
import asyncio, sys
import numpy as np
sys.path.insert(0,"/srv/app")
from sqlalchemy import select
from app.db.models.aoi import AOI
from app.db.models.corridor import Corridor, CorridorSegment
from app.db.models.insar import InSARDeformationMetric, InSARJob
from app.db.models.historical_events import HistoricalLandslideEvent
from app.db.session import get_sessionmaker

async def m():
    sm=get_sessionmaker()
    async with sm() as db:
        ids=(await db.execute(select(CorridorSegment.aoi_id).join(Corridor,Corridor.id==CorridorSegment.corridor_id).where(Corridor.code=="thakot_dasu_kkh"))).scalars().all()
        evs=(await db.execute(select(HistoricalLandslideEvent.nearest_segment_aoi_id, HistoricalLandslideEvent.event_date)
             .where(HistoricalLandslideEvent.nearest_segment_aoi_id.in_(ids))
             .where(HistoricalLandslideEvent.event_date.isnot(None)))).all()
        mets=(await db.execute(select(InSARDeformationMetric.aoi_id,
                InSARDeformationMetric.mean_los_displacement_mm,
                InSARDeformationMetric.coherence_mean,
                InSARJob.reference_acquired_at, InSARJob.secondary_acquired_at)
             .join(InSARJob, InSARJob.id==InSARDeformationMetric.insar_job_id)
             .where(InSARDeformationMetric.aoi_id.in_(ids))
             .where(InSARJob.status=="processed"))).all()
    print("metrics:",len(mets)," events:",len(evs)," segments:",len(ids))
    coh=[r.coherence_mean for r in mets if r.coherence_mean is not None]
    print("coherence: median=%.3f  share<0.3 (unreliable)=%.0f%%"%(np.median(coh),100*np.mean([c<0.3 for c in coh])))
    dates=[r.reference_acquired_at for r in mets if r.reference_acquired_at]
    if dates: print("InSAR acquisition range: %s .. %s"%(min(dates).date(),max(dates).date()))
    ev_segs={e.nearest_segment_aoi_id for e in evs}
    ev_dates=sorted({e.event_date.date() for e in evs})
    print("event date range: %s .. %s"%(ev_dates[0],ev_dates[-1]))
    print("segments that hosted >=1 real slide: %d / %d"%(len(ev_segs),len(ids)))
    # per-segment absolute deformation, reliable metrics only
    per={}
    for r in mets:
        if r.mean_los_displacement_mm is None: continue
        if r.coherence_mean is not None and r.coherence_mean<0.3: continue
        per.setdefault(r.aoi_id,[]).append(abs(r.mean_los_displacement_mm))
    stat={k:(np.mean(v),np.percentile(v,95),len(v)) for k,v in per.items()}
    a=[s[0] for k,s in stat.items() if k in ev_segs]
    b=[s[0] for k,s in stat.items() if k not in ev_segs]
    print("\nmean |LOS displacement| (mm), reliable metrics only:")
    print("  slide-hosting segments  n=%2d  mean=%.2f median=%.2f"%(len(a),np.mean(a),np.median(a)) if a else "  none")
    print("  other segments          n=%2d  mean=%.2f median=%.2f"%(len(b),np.mean(b),np.median(b)) if b else "  none")
    if a and b:
        from sklearn.metrics import roc_auc_score
        yy=[1]*len(a)+[0]*len(b); xx=a+b
        print("  AUC of deformation alone (slide-hosting vs not): %.3f"%roc_auc_score(yy,xx))
asyncio.run(m())
