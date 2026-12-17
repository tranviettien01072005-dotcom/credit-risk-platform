import katex from 'katex';
import 'katex/dist/katex.min.css';

export function Formula({tex}:{tex:string}) {
  const html = katex.renderToString(tex,{throwOnError:true, trust:false});
  return <span className="sc-math" dangerouslySetInnerHTML={{__html:html}}/>;
}

export function LossFormulas(){
  return <div className="loss-math">
    <div>Dư nợ khi vỡ nợ<Formula tex={"\\mathrm{EAD}=D+\\mathrm{CCF}\\cdot U"}/></div>
    <div>Tổn thất 12 tháng<Formula tex={"\\displaystyle \\mathrm{ECL}_{12}=\\frac{p\\,L\\,\\mathrm{EAD}}{\\sqrt{1+r}}"}/></div>
    <div>Tổn thất trọn đời<Formula tex={"\\displaystyle \\mathrm{ECL}_{\\rm life}=\\sum_{t=1}^{T}\\frac{q_t\\,L\\,\\mathrm{EAD}}{(1+r)^{t/12}}"}/></div>
    <p className="note">D và U là phần đã rút và chưa rút. L là tỷ lệ tổn thất (LGD), r là lãi suất hiệu dụng năm, p là PD 12 tháng và <Formula tex="q_t"/> là xác suất vỡ nợ biên trong tháng t. T là số tháng mô phỏng.</p>
  </div>;
}
