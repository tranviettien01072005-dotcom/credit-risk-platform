import { useState } from 'react';
import { ChartColumn, Table2, Info } from 'lucide-react';
import { Card, PageHeader } from '../components/ui';
import { num, pct, pct1 } from '../lib/format';
import type { DashboardData, HistBin } from '../types';
import './eda.css';

const labels: Record<string,string> = {
  EXT_SOURCE_2:'Điểm tín dụng bên ngoài', EXT_MEAN:'Điểm bên ngoài trung bình',
  AMT_CREDIT:'Giá trị khoản vay', AGE_YEARS:'Tuổi khách hàng',
  inst_late_rate:'Tỷ lệ trả chậm', CREDIT_TO_INCOME:'Khoản vay / thu nhập',
  SCORE:'Điểm tín dụng mô hình', NAME_CONTRACT_TYPE:'Loại hợp đồng', CODE_GENDER:'Giới tính',
  NAME_EDUCATION_TYPE:'Học vấn', NAME_INCOME_TYPE:'Nguồn thu nhập',
  NAME_FAMILY_STATUS:'Tình trạng gia đình', NAME_HOUSING_TYPE:'Nhà ở',
};
function combine(bins: HistBin[], compact: boolean) {
  const step = compact && bins.length > 12 ? 2 : 1;
  const rows = [];
  for (let i=0; i<bins.length; i+=step) {
    const first=bins[i], next=step===2 ? bins[i+1] : undefined;
    const good=first.good+(next?.good??0), bad=first.bad+(next?.bad??0);
    rows.push({lo:first.bin_left,hi:next?.bin_right??first.bin_right,good,bad,n:good+bad,rate:bad/(good+bad||1)});
  }
  return rows;
}
function Distribution({bins,name}:{bins:HistBin[];name:string}) {
  const [compact,setCompact]=useState(true);
  const [compare,setCompare]=useState(false);
  const [table,setTable]=useState(false);
  const [selected,select]=useState(0);
  const rows=combine(bins,compact);
  if (!rows.length) return <p>Chưa có dữ liệu.</p>;
  const good=rows.reduce((s,r)=>s+r.good,0), bad=rows.reduce((s,r)=>s+r.bad,0);
  const baseline=bad/(good+bad||1);
  const values=rows.map(r=>compare?[r.good/(good||1),r.bad/(bad||1)]:[r.rate]);
  const max=Math.max(.01,...values.flat());
  const fmt=(v:number)=>name==='inst_late_rate'?pct1(v):num(v,name.startsWith('EXT')?3:name==='AMT_CREDIT'?0:1);
  const active=rows[selected];
  const range=(r:typeof active)=>fmt(r.lo)+' – '+fmt(r.hi);
  return <>
    <div className="eda-tools">
      <div className="seg">
        <button aria-pressed={!compare} onClick={()=>setCompare(false)}>Tỷ lệ nợ xấu</button>
        <button aria-pressed={compare} onClick={()=>setCompare(true)}>Phân phối hai lớp</button>
      </div>
      {bins.length>12 && <select aria-label="Số nhóm" value={compact?'short':'full'} onChange={e=>{setCompact(e.target.value==='short');select(0)}}>
        <option value="short">{Math.ceil(bins.length/2)} nhóm</option><option value="full">{bins.length} nhóm</option>
      </select>}
      <button className="eda-toggle" onClick={()=>setTable(!table)}>{table?<ChartColumn size={16}/>:<Table2 size={16}/>}{table?'Biểu đồ':'Bảng số liệu'}</button>
    </div>
    <div className="eda-key">{compare?<><span>Không nợ xấu</span><span>Nợ xấu</span></>:<><span>Không vượt trung bình</span><span>Trên trung bình</span></>}
      <b>{num(good+bad)} hồ sơ · Nợ xấu {pct(baseline)}</b></div>
    {table?<div className="table-wrap"><table><thead><tr><th>Khoảng giá trị</th><th>Hồ sơ</th><th>Không nợ xấu</th><th>Nợ xấu</th><th>Tỷ lệ nợ xấu</th><th>% lớp tốt</th><th>% lớp xấu</th></tr></thead>
      <tbody>{rows.map((r,i)=><tr key={i}><td>{range(r)}</td><td>{num(r.n)}</td><td>{num(r.good)}</td><td>{num(r.bad)}</td><td>{pct(r.rate)}</td><td>{good?pct(r.good/good):'—'}</td><td>{bad?pct(r.bad/bad):'—'}</td></tr>)}</tbody></table></div>:
    <>
      <div className="eda-scroll"><div className="eda-bars" style={{minWidth:rows.length*(compare?108:76)}}>
        {rows.map((r,i)=><button key={i} aria-pressed={selected===i} aria-label={range(r)+' · '+pct(r.rate)+' nợ xấu'}
          onFocus={()=>select(i)} onMouseEnter={()=>select(i)} onClick={()=>select(i)}>
          {values[i].map((v,j)=><span key={j} className={compare?j?'warm':'':' '+(r.rate>baseline?'warm':'')}
            style={{height:100*v/max+'%'}}><b>{pct1(v)}</b></span>)}
          <small>{fmt(r.lo)}<br/>{fmt(r.hi)}</small>
        </button>)}
      </div></div>
      <div className="eda-detail"><b>{range(active)}</b><span>{num(active.n)} hồ sơ</span><span>{num(active.bad)} nợ xấu</span><strong>{pct(active.rate)} nợ xấu</strong></div>
    </>}
    <p className="eda-help"><Info size={16}/>{compare?'Mỗi màu cộng lại bằng 100% trong lớp tương ứng. Chọn nhóm để xem số lượng hồ sơ.':'Tỷ lệ nợ xấu bằng số hồ sơ nợ xấu chia cho tổng hồ sơ trong từng khoảng. Các mốc được làm tròn và bỏ qua hồ sơ thiếu giá trị.'}</p>
  </>;
}
export function EdaPage({data}:{data:DashboardData}) {
  const {eda}=data;
  const features=[...Object.keys(eda.histograms),'SCORE'];
  const [name,choose]=useState(features[0]);
  const cats=Object.keys(eda.categorical_default_rates);
  const [cat,setCat]=useState(cats.includes('NAME_INCOME_TYPE')?'NAME_INCOME_TYPE':cats[0]);
  const groups=[...(eda.categorical_default_rates[cat]??[])].sort((a,b)=>b.bad_rate-a.bad_rate);
  const [more,expand]=useState(false);
  return <div className="eda">
    <PageHeader title="Khám phá dữ liệu" subtitle="So sánh rủi ro theo từng đặc điểm của hồ sơ vay."/>
    <Card title={labels[name]??name} subtitle={name==='SCORE'?'Tập kiểm thử':name+' · Tập huấn luyện'}
      actions={<select aria-label="Chọn biến" value={name} onChange={e=>choose(e.target.value)}>{features.map(f=><option key={f} value={f}>{labels[f]??f}</option>)}</select>}>
      <Distribution key={name} name={name} bins={name==='SCORE'?eda.score_histogram_test:eda.histograms[name]}/>
    </Card>
    <div className="grid-2">
      <Card title="Nợ xấu theo nhóm" actions={cats.length>0&&<select aria-label="Biến phân loại" value={cat} onChange={e=>setCat(e.target.value)}>{cats.map(c=><option key={c} value={c}>{labels[c]??c}</option>)}</select>}>
        {groups.map(c=><div key={c.cat} className="eda-row"><span>{c.cat} <small>· {num(c.bad)}/{num(c.n)} hồ sơ</small></span><b>{pct1(c.bad_rate)}</b><div><i style={{width:100*c.bad_rate+'%'}}/></div></div>)}
      </Card>
      <Card title="Tỷ lệ thiếu dữ liệu" actions={eda.missing_top.length>7&&<button className="link" onClick={()=>expand(!more)}>{more?'Thu gọn':'Xem thêm'}</button>}>
        {eda.missing_top.slice(0,more?undefined:7).map(m=><div key={m.feature} className="eda-row missing"><span>{m.feature}</span><b>{pct1(m.missing_rate)}</b><div><i style={{width:100*m.missing_rate+'%'}}/></div></div>)}
      </Card>
    </div>
    <p className="note">Các khác biệt giữa nhóm chỉ mô tả mẫu quan sát. Nhóm ít hồ sơ có thể có tỷ lệ biến động lớn.</p>
  </div>;
}
