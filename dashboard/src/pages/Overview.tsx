import { useState } from 'react';
import { ArrowRight, UsersRound, Gauge, CircleAlert, ChartNoAxesCombined, Plus, CheckCircle2 } from 'lucide-react';
import { Card, PageHeader } from '../components/ui';
import { metric, num, pct, score } from '../lib/format';
import type { DashboardData } from '../types';
import type { PageId } from '../App';

const names: Record<string,string> = { lightgbm:'LightGBM', logreg:'Logistic Regression', tree:'Decision Tree', dummy:'Dummy', rf:'Random Forest', woe_logreg:'WoE Logistic', gbdt:'Gradient Boosting', xgboost:'XGBoost', catboost:'CatBoost' };
export function Overview({ data, onNavigate }: { data: DashboardData; onNavigate: (page: PageId) => void }) {
  const {results, split} = data.benchmark;
  const best = results.find(r => r.role === 'champion') ?? results[0];
  const [choice, choose] = useState(best.model);
  const [hover, focus] = useState<number>();
  const points = data.calibration.curves?.[choice] ?? [];
  const ceiling = Math.max(.04,Math.ceil(5*Math.max(...points.flatMap(p=>[p.observed,p.mean_predicted])))*.2);
  const x = (i:number) => 100*i/Math.max(1,points.length-1);
  const y = (v:number) => 100-100*v/ceiling;
  const line = (k:'observed'|'mean_predicted')=>points.map((p,i)=>x(i)+','+y(p[k])).join(' ');
  const sets = [['Huấn luyện','train'],['Xác thực','val'],['Kiểm thử','test']];
  const total = data.data_quality.target.rows;
  const a = 100*split.train.n/total, b = a+100*split.val.n/total;
  const stats = [
    {label:'Tổng hồ sơ',value:num(total),icon:UsersRound,hint:num(split.test.n)+' hồ sơ kiểm thử'},
    {label:'ROC-AUC',value:metric(best.test_roc_auc,4),icon:ChartNoAxesCombined,hint:names[best.model]+' · Kiểm thử'},
    {label:'Tỷ lệ nợ xấu',value:pct(split.test.bad_rate),icon:CircleAlert,hint:'Quan sát trên tập kiểm thử'},
    {label:'Điểm trung bình',value:score(data.risk.portfolio.mean_score),icon:Gauge,hint:'PD trung bình '+pct(data.risk.portfolio.mean_pd)}
  ];
  return <div className="overview">
    <div className="banner">
    <svg className="waves" viewBox="0 0 900 160" preserveAspectRatio="none" aria-hidden="true">
      {Array.from({length:31},(_,i)=><path key={i} d={'M0 '+(180-i*2)+' C270 '+(160-i*5)+' 275 '+(-120+i*7)+' 530 '+(60+i*3)+' S765 '+(220-i*6)+' 940 '+(-15+i*4)} fill="none" stroke="currentColor" strokeWidth=".9"/>)}
    </svg>
    <PageHeader title="Tổng quan tín dụng" subtitle="Hiệu suất mô hình và rủi ro trên tập kiểm thử">
      <button className="btn-primary" onClick={()=>onNavigate('loanassessment')}><Plus size={17}/> Chấm điểm hồ sơ</button>
    </PageHeader></div>
    <div className="metrics">{stats.map(({icon:Icon,label,value,hint})=>
      <section key={label}><Icon size={19}/>{label}<strong>{value}</strong><small>{hint}</small></section>)}</div>
    <div className="insights">
      <Card title="Xác suất vỡ nợ" subtitle="Theo nhóm rủi ro từ thấp đến cao" actions={
        <select aria-label="Mô hình" value={choice} onChange={e=>choose(e.target.value)}>
          {results.map(r=><option key={r.model} value={r.model}>{names[r.model] ?? r.model}</option>)}
        </select>}>
        {points.length ? <>
        <div className="legend"><span>Dự báo</span><span>Thực tế</span></div>
        <div className="plot">
          {[0,1,2,3,4].map(i=><div className="axis" key={i} style={{top:i*25+'%'}}><span>{pct(ceiling*(4-i)/4,0)}</span></div>)}
          <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
            <defs><linearGradient id="fill" x2="0" y2="1"><stop stopColor="#6469f3" stopOpacity=".25"/><stop offset="1" stopColor="#6469f3" stopOpacity=".01"/></linearGradient></defs>
            <polygon points={'0,100 '+line('mean_predicted')+' 100,100'} fill="url(#fill)"/>
            <polyline points={line('observed')} stroke="#f18b43" strokeDasharray="5 5"/>
            <polyline points={line('mean_predicted')} stroke="#5055d9"/>
          </svg>
          {points.map((p,i)=><button key={i} className="dot" style={{left:x(i)+'%',top:y(p.mean_predicted)+'%'}}
            aria-label={'Nhóm '+(i+1)+' dự báo '+pct(p.mean_predicted)+' thực tế '+pct(p.observed)}
            onFocus={()=>focus(i)} onBlur={()=>focus(undefined)} onMouseEnter={()=>focus(i)} onMouseLeave={()=>focus(undefined)}>
            {hover===i && <span style={i>=points.length/2?{right:0}:{left:0}}>Nhóm {i+1}<br/>Dự báo {pct(p.mean_predicted)}<br/>Thực tế {pct(p.observed)}</span>}
          </button>)}
          <div className="ticks">{points.map((_,i)=><span key={i}>{i+1}</span>)}</div>
        </div></> : <p>Chưa có dữ liệu hiệu chỉnh.</p>}
      </Card>
      <Card title="Phân bổ dữ liệu">
        <div className="ring" style={{background:'conic-gradient(#5258da 0 '+a+'%,#31b6ac '+a+'% '+b+'%,#ffba66 '+b+'% 100%)'}}>
          <div><b>{num(total)}</b>Hồ sơ</div>
        </div>
        {sets.map(([label,key])=><div className="portion" key={key}>{label}<b>{num(split[key].n)}</b><span>{pct(split[key].n/total,0)}</span></div>)}
      </Card>
    </div>
    <Card title="So sánh mô hình" actions={<button className="link" onClick={()=>onNavigate('benchmark')}>Chi tiết <ArrowRight size={15}/></button>}>
      <table><thead><tr><th>Mô hình</th><th>AUC xác thực</th><th>AUC kiểm thử</th><th>Gini</th><th>KS</th><th>Brier</th></tr></thead>
      <tbody>{[...results].sort((u,v)=>(v.val_roc_auc??0)-(u.val_roc_auc??0)).map(r=><tr key={r.model}>
        <td>{names[r.model]??r.model} {r===best && <em><CheckCircle2 size={13}/> Đang dùng</em>}</td>
        {[r.val_roc_auc,r.test_roc_auc,r.test_gini,r.test_ks,r.test_brier].map((v,i)=><td key={i}>{metric(v,4)}</td>)}
      </tr>)}</tbody></table>
    </Card>
    <p className="note">Mô hình được chọn theo AUC xác thực. Kết quả nghiên cứu chỉ dùng để tham khảo.</p>
  </div>;
}
