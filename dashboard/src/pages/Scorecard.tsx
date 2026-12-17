import { useMemo, useState } from 'react';
import { Badge, Card, DataTable, PageHeader, type Column } from '../components/ui';
import { gradeForPd, int, metric, num, pct1, score as fmtScore } from '../lib/format';
import type { DashboardData, ScorecardBin } from '../types';


import { Formula } from '../components/Formula';
import './scorecard.css';

const bounds = [0, .01, .025, .05, .1, .2, 1];
const EPS = 1e-6;
const decimal = (n:number,d=2)=>num(n,d).replace(',', '{,}');
const edit = (v:number)=>String(+v.toFixed(6)).replace('.',',');

export function ScorecardPage({data}:{data:DashboardData}) {
  const sc = data.scorecard;
  const {base_score,base_odds,pdo}=sc.scorecard;
  const [feature,setFeature]=useState('');
  const [input,setInput]=useState({kind:'pd',text:'5'});
  const value=Number(input.text.trim().replace(',','.'));
  const toScore=(p:number)=>sc.offset+sc.factor*Math.log((1-p)/p);
  const pd=input.kind==='pd'?value/100:1/(1+Math.exp((value-sc.offset)/sc.factor));
  const valid=/^(\d+([.,]\d*)?|[.,]\d+)$/.test(input.text.trim()) && pd>=EPS-1e-14 && pd<=1-EPS+1e-14;
  const grade=valid?gradeForPd(pd):'';
  const score=valid?toScore(pd):0;
  const limits=bounds.map(p=>decimal(toScore(Math.max(EPS,Math.min(1-EPS,p))),1));
  const rate=(p:number)=>decimal(100*p,Number.isInteger(p*100)?0:1)+'\\%';
  const ivMap = useMemo(() => new Map(sc.iv.map((r) => [r.feature, r.iv])), [sc.iv]);
  const features = useMemo(
    () => [...new Set(sc.bins.map((b) => b.feature))].sort((a, b) => (ivMap.get(b) ?? 0) - (ivMap.get(a) ?? 0)),
    [sc.bins, ivMap],
  );
  const activeFeature = feature || features[0] || '';
  const visibleBins = feature === '__all__' ? sc.bins : sc.bins.filter((b) => b.feature === activeFeature);

  const binCols: Array<Column<ScorecardBin>> = [
    ...(feature === '__all__'
      ? [
          {
            key: 'feature',
            header: 'Biến',
            render: (r: ScorecardBin) => <span className="mono">{r.feature}</span>,
            sortValue: (r: ScorecardBin) => r.feature,
          },
        ]
      : []),
    {
      key: 'bin',
      header: 'Khoảng giá trị',
      render: (r) => (
        <span className="mono">
          {r.interval && r.interval !== r.bin ? (
            <>
              {r.interval} <span className="muted tiny">({r.bin})</span>
            </>
          ) : (
            r.bin
          )}
        </span>
      ),
      sortValue: (r) => r.bin,
    },
    { key: 'count', header: 'Số hồ sơ', align: 'right', render: (r) => int(r.count), sortValue: (r) => r.count },
    { key: 'bad_rate', header: 'Tỷ lệ nợ xấu', align: 'right', render: (r) => pct1(r.bad_rate), sortValue: (r) => r.bad_rate },
    { key: 'woe', header: 'WoE', align: 'right', render: (r) => metric(r.woe, 3), sortValue: (r) => r.woe },
    {
      key: 'coefficient',
      header: 'Hệ số',
      align: 'right',
      render: (r) => metric(r.coefficient, 3),
      sortValue: (r) => r.coefficient,
    },
    { key: 'points', header: 'Điểm', align: 'right', render: (r) => num(r.points, 2), sortValue: (r) => r.points },
  ];


  return <div className="sc">
    <PageHeader title="Thẻ điểm tín dụng" subtitle="Quy đổi xác suất vỡ nợ thành điểm và tra cứu hạng rủi ro."/>
    <div className="grid-2">
      <Card title="Quy đổi hai chiều" subtitle="Nhập một trong hai giá trị để cập nhật kết quả." actions={<button className="link" onClick={()=>setInput({kind:'pd',text:'5'})}>Đặt lại</button>}>
        <div className="sc-fields">
          <label>Xác suất vỡ nợ (%)<input id="sc-pd" inputMode="decimal" value={input.kind==='pd'?input.text:valid?edit(100*pd):''} onChange={e=>setInput({kind:'pd',text:e.target.value})}/></label>
          <span>⇄</span>
          <label>Điểm tín dụng<input id="sc-score" inputMode="decimal" value={input.kind==='score'?input.text:valid?edit(+score.toFixed(2)):''} onChange={e=>setInput({kind:'score',text:e.target.value})}/></label>
        </div>
        {!valid && <p role="alert" className="text-bad">{input.kind==='pd'?'Nhập từ 0,0001% đến 99,9999%.':'Nhập điểm từ '+num(Math.ceil(toScore(1-EPS)*100)/100,2)+' đến '+num(Math.floor(toScore(EPS)*100)/100,2)+'.'}</p>}
        <input aria-label="Xác suất vỡ nợ theo phần trăm" className="slider" type="range" min="0.0001" max="99.9999" step="any" value={valid?100*pd:5} onChange={e=>setInput({kind:'pd',text:edit(+e.target.value)})}/>
        <div className="sc-result" aria-live="polite">
          <div>Hạng<b>{grade||'—'}</b></div>
          <div>Điểm<b>{valid?fmtScore(score):'—'}</b></div>
          <div>PD<b>{valid?(pd*100).toLocaleString('vi-VN',{minimumFractionDigits:2,maximumFractionDigits:4})+'%':'—'}</b></div>
        </div>
        <p className="note">Điểm chuẩn <b>{base_score}</b> ứng với tỷ lệ hồ sơ tốt trên hồ sơ xấu <b>{base_odds}:1</b>. Khi tỷ lệ này tăng gấp đôi, điểm tăng thêm <b>{pdo}</b>.</p>
      </Card>
      <Card title="Hạng rủi ro" subtitle="Điểm càng cao, xác suất vỡ nợ càng thấp.">
        <div className="table-wrap"><table className="grade-table">
          <thead><tr><th>Hạng</th><th>Xác suất</th><th>Điểm</th></tr></thead>
          <tbody>{bounds.slice(0,-1).map((lo,i)=>{
            const hi=bounds[i+1], letter=gradeForPd(lo);
            const pdRange=(i?rate(lo)+'\\le ':'')+'p'+(i<5?'<'+rate(hi):'');
            const scoreRange=(i<5?limits[i+1]+'<':'')+'S'+(i?'\\le '+limits[i]:'');
            return <tr key={letter} aria-current={grade===letter?'true':undefined}>
              <td><Badge tone={i<2?'good':i===2?'info':i<5?'warn':'bad'}>{letter}</Badge></td>
              <td><Formula tex={pdRange}/></td><td><Formula tex={scoreRange}/></td>
            </tr>
          })}</tbody>
        </table></div>
        <p className="note">Mốc điểm làm tròn đến một chữ số thập phân. Hạng được xác định theo PD chưa làm tròn.</p>
      </Card>
    </div>
    <Card title="Công thức quy đổi" subtitle="p là xác suất dưới dạng số thập phân. S là điểm tín dụng.">
      <div className="sc-equations">
        <div>Từ xác suất sang điểm<Formula tex={"\\displaystyle S=O+F\\ln\\!\\left(\\frac{1-p}{p}\\right)"}/></div>
        <div>Từ điểm sang xác suất<Formula tex={"\\displaystyle p=\\frac{1}{1+e^{(S-O)/F}}"}/></div>
        <div>Hệ số quy đổi<Formula tex={'\\displaystyle F=\\frac{'+pdo+'}{\\ln 2}\\approx '+decimal(sc.factor,4)}/></div>
        <div>Độ lệch<Formula tex={'O='+base_score+'-F\\ln '+base_odds+'\\approx '+decimal(sc.offset,4)}/></div>
      </div>
    </Card>
      <Card
        title="Điểm theo nhóm giá trị"
        subtitle="Mô hình logistic WoE trước hiệu chỉnh · Các biến xếp theo IV"
        actions={
          <label className="inline-field">
            <span>Biến</span>
            <select value={activeFeature} onChange={(e) => setFeature(e.target.value)}>
              {features.map((f) => (
                <option key={f} value={f}>
                  {f} · IV {num(ivMap.get(f), 3)}
                </option>
              ))}
              <option value="__all__">Tất cả biến</option>
            </select>
          </label>
        }
      >

        <div className="sc-equations">
          <div>Điểm nhóm b của biến j<Formula tex={"P_{j,b}=-F\\beta_j\\,\\mathrm{WoE}_{j,b}"}/></div>
          <div>Điểm nền<Formula tex={'S_0=O-F\\beta_0\\approx '+decimal(sc.base_points)}/></div>
          <div>Tổng điểm WoE<Formula tex={"\\displaystyle S_{\\rm WoE}=S_0+\\sum_{j=1}^{m}P_{j,b(j)}"}/></div>
        </div>
        <p className="note">Mỗi biến đóng góp một nhóm giá trị. Bảng này giải thích mô hình WoE riêng, còn mô hình đang phục vụ là {data.meta.champion}.</p>
        <DataTable key={activeFeature} caption="Điểm theo nhóm" rows={visibleBins} rowKey={r=>r.feature+'.'+r.bin} columns={binCols} maxHeight={480}/>
      </Card>
    </div>;
}
