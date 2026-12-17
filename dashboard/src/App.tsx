import { LayoutDashboard, Database, ChartColumn, SlidersHorizontal, Trophy, ChartSpline, CreditCard, BrainCircuit, Scale, Activity, ShieldCheck, ClipboardCheck, FileCheck2, Calculator, Menu, X, CalendarDays, Layers3, Search, PanelLeft, ChevronRight, BookOpen, ChartNoAxesCombined } from 'lucide-react';
import { useEffect, useRef, useState } from 'react';
import { fetchDashboard, LOAD_ERROR_MESSAGE } from './lib/api';
import type { DashboardData } from './types';
import { Overview } from './pages/Overview';
import { DataQualityPage } from './pages/DataQuality';
import { EdaPage } from './pages/Eda';
import { FeatureSelectionPage } from './pages/FeatureSelection';
import { BenchmarkPage } from './pages/Benchmark';
import { CalibrationPage } from './pages/Calibration';
import { ScorecardPage } from './pages/Scorecard';
import { XaiPage } from './pages/Xai';
import { FairnessPage } from './pages/Fairness';
import { MonitoringPage } from './pages/Monitoring';
import { RiskPage } from './pages/Risk';
import { GovernancePage } from './pages/Governance';
import { LoanAssessmentPage } from './pages/LoanAssessment';
import { EclSimulatorPage } from './pages/EclSimulator';

const pages = {
  overview: { title: 'Tổng quan', component: Overview },
  dataquality: { title: 'Chất lượng dữ liệu', component: DataQualityPage },
  eda: { title: 'Khám phá dữ liệu', component: EdaPage },
  featureselection: { title: 'Lựa chọn biến', component: FeatureSelectionPage },
  benchmark: { title: 'So sánh mô hình', component: BenchmarkPage },
  calibration: { title: 'Hiệu chỉnh PD', component: CalibrationPage },
  scorecard: { title: 'Thẻ điểm', component: ScorecardPage },
  xai: { title: 'Giải thích mô hình', component: XaiPage },
  fairness: { title: 'Công bằng', component: FairnessPage },
  monitoring: { title: 'Giám sát', component: MonitoringPage },
  risk: { title: 'Rủi ro danh mục', component: RiskPage },
  governance: { title: 'Quản trị mô hình', component: GovernancePage },
  loanassessment: { title: 'Chấm điểm hồ sơ', component: LoanAssessmentPage },
  eclsimulator: { title: 'Mô phỏng ECL', component: EclSimulatorPage },
};
export type PageId = keyof typeof pages;

const icons = [LayoutDashboard, Database, ChartColumn, SlidersHorizontal, Trophy, ChartSpline, CreditCard, BrainCircuit, Scale, Activity, ShieldCheck, ClipboardCheck, FileCheck2, Calculator];
const groups: Record<number,string> = {0:'Phân tích',4:'Mô hình',8:'Quản trị rủi ro',12:'Công cụ'};

function currentPage(): PageId {
  const key = location.hash.slice(1);
  return Object.prototype.hasOwnProperty.call(pages, key) ? key as PageId : 'overview';
}

export default function App() {
  const [compact,setCompact]=useState(false);
  const [search,setSearch]=useState('');
  const searchBox=useRef<HTMLInputElement>(null);
  const normalize=(s:string)=>s.normalize('NFD').replace(/[\u0300-\u036f]/g,'').toLowerCase().replaceAll('đ','d');
  const matches=Object.entries(pages).filter(([key,item])=>normalize(item.title+' '+key).includes(normalize(search.trim())));
  function navigate(){
    setSearch('');
    setOpen(false);
  }
  useEffect(()=>{
    function shortcut(e:KeyboardEvent) {
      if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==='k'){
        e.preventDefault();
        setCompact(false);
        setOpen(window.innerWidth<=1050);
        requestAnimationFrame(()=>searchBox.current?.focus());
      }
    }
    window.addEventListener('keydown',shortcut);
    return ()=>window.removeEventListener('keydown',shortcut);
  },[]);
  const [open, setOpen] = useState(false);
  const [page, setPage] = useState(currentPage);
  const [data, setData] = useState<DashboardData>();
  const [failure, setFailure] = useState('');
  useEffect(() => {
    const controller = new AbortController();
    const update = () => { setPage(currentPage()); window.scrollTo(0, 0); };
    window.addEventListener('hashchange', update);
    fetchDashboard(controller.signal).then(setData).catch((err) => {
      if (!controller.signal.aborted) setFailure(err instanceof Error && err.message.startsWith('Báo cáo') ? err.message : LOAD_ERROR_MESSAGE);
    });
    return () => {
      controller.abort();
      window.removeEventListener('hashchange', update);
    };
  }, []);
  const Page = pages[page].component;
  return <div className={compact?"shell collapsed":"shell"} data-page={page}>
    {open && <button className="shade" aria-label="Đóng menu" onClick={() => setOpen(false)} />}
    <nav className={open ? 'opened' : ''} aria-label="Điều hướng" onKeyDown={e => {if(e.key==='Escape')setOpen(false)}}>
      <div className="brand"><a href="#overview" aria-label="CRIP · Tổng quan" onClick={navigate}><ChartNoAxesCombined/><span>CRIP</span></a>
        <button className="mobile" aria-label="Đóng" onClick={navigate}><X/></button></div>
      <div className="nav-search"><Search size={16}/><input type="search" aria-label="Tìm trang" placeholder="Tìm trang..." ref={searchBox} value={search}
        onChange={e=>setSearch(e.target.value)} onKeyDown={e=>{
          if(e.key==='Enter' && matches.length){location.hash=matches[0][0];navigate()}
          if(e.key==='Escape'){e.stopPropagation();setSearch('');}
        }}/>{!search&&<kbd>Ctrl K</kbd>}</div>
      {!matches.length && <p className="note">Không tìm thấy trang.</p>}
      {Object.entries(pages).map(([key, item], i) => {
        if(!matches.some(([id])=>id===key)) return null;
        const Icon = icons[i];
        return <div key={key}>
          {!search && groups[i] && <div className="group">{groups[i]}</div>}
          <a href={'#' + key} onClick={navigate} title={item.title} aria-label={item.title} aria-current={page === key ? 'page' : undefined}><Icon size={18}/><span>{item.title}</span></a>
        </div>;
      })}
      <a href="/docs" target="_blank" rel="noreferrer" className="api-doc" aria-label="Tài liệu API" title="Tài liệu API"><BookOpen size={18}/><span>Tài liệu API</span></a>
    </nav>
    <main>
      <div className="topline">
        <button aria-label="Mở menu" className="mobile" onClick={()=>setOpen(true)}><Menu/></button>
        <button className="fold" aria-label={compact?'Mở rộng menu':'Thu gọn menu'} onClick={()=>{setCompact(!compact);setSearch('');requestAnimationFrame(()=>window.dispatchEvent(new Event('resize')))}}><PanelLeft size={18}/></button>
        <span className="crumb"><Layers3 size={16}/>{!data ? 'CRIP' : data.meta.synthetic ? 'Dữ liệu giả lập' : 'Home Credit'}<ChevronRight size={14}/></span>
        <b>{pages[page].title}</b>
        {data && <><time><CalendarDays size={16}/> {new Date(data.meta.generated_at).toLocaleDateString('vi-VN')}</time>
        <a href="#benchmark" className="model-tag" title="Xem mô hình trong báo cáo">{data.meta.champion}</a></>}
      </div>
      {page === 'eclsimulator' ? <EclSimulatorPage /> :
       page === 'loanassessment' ? <LoanAssessmentPage /> :
       data ? <Page data={data} onNavigate={key => { location.hash = key; }} /> :
       failure ? <div role="alert">{failure} <button onClick={() => location.reload()}>Thử lại</button></div> :
       <div role="status">Đang tải báo cáo…</div>}
    </main>
  </div>;
}
