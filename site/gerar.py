#!/usr/bin/env python3
"""
site/gerar.py — site estático "Qualidade dos Lucros" (www.alissonprata.io/qualidade)
=============================================================================
Duas seções: empresas não financeiras (M-Score de Beneish, em /) e bancos (sinais CAMELS, em /bancos/).
Gera site/public/index.html e site/public/vercel.json. Os números vêm de
site/public/dados.json, produzido por build_static_site.py; a página só lê e mostra.
Mesma identidade visual do alissonprata.io (Inter + Newsreader, tokens claro/escuro).
11/12/2026 (pedido do Alisson): o site passa a morar em www.alissonprata.io/qualidade. As páginas continuam sendo
geradas e publicadas aqui; o alissonprata.io serve /qualidade/ e /en/qualidade/ buscando deste projeto na Vercel
(rewrite). Por isso links e dados levam o prefixo /qualidade, que este projeto atende com um rewrite para a raiz, e o
endereço antigo (beneish.alissonprata.io) redireciona para o novo, menos os .json, que outros projetos leem daqui.
Cabeçalho, rodapé e paleta são cópias dos do alissonprata.io (site/gerar.py do grafo-credito): mudou lá, muda aqui.
"""

from pathlib import Path
import json

import i18n

PUBLICO = Path(__file__).resolve().parent / "public"

CSP = ("default-src 'self'; script-src 'self' 'unsafe-inline' https://cdnjs.cloudflare.com; "
       "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com https://cdnjs.cloudflare.com; "
       "font-src 'self' https://fonts.gstatic.com https://cdnjs.cloudflare.com; img-src 'self' data:; connect-src 'self'; "
       "frame-ancestors 'none'; base-uri 'self'; form-action 'none'; object-src 'none'; upgrade-insecure-requests")

CSS = """
:root{color-scheme:light;--mono:"IBM Plex Mono",ui-monospace,SFMono-Regular,Menlo,monospace;--bg:#f7f4ee;--surface:#fffdf9;--surface-2:#efe9de;--ink:#1d1b17;--ink-2:#57524a;--ink-3:#6f695e;--line:#e4ddcf;--line-2:#d3c9b6;--accent:#1f5592;--ouro:#8a6a2f;
 --neg-2:#1c5cab;--neg-1:#86b6ef;--neu:#dcd5c8;--pos-1:#f0a3a2;--pos-2:#c7302f;--aviso:#b26a00;--sombra:0 1px 2px rgba(16,16,15,.04),0 4px 16px rgba(16,16,15,.05)}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])){color-scheme:dark;--bg:#0d1b2a;--surface:#122436;--surface-2:#18304a;--ink:#e6edf3;--ink-2:#a9bccf;--ink-3:#8499ae;--line:#1f3247;--line-2:#2b4562;--accent:#6aaee8;--ouro:#d4af37;
 --neg-2:#3987e5;--neg-1:#1c4f8f;--neu:#2e4560;--pos-1:#8f3534;--pos-2:#e66767;--aviso:#e0a040;--sombra:0 1px 2px rgba(0,0,0,.3)}}
:root[data-theme="dark"]{color-scheme:dark;--bg:#0d1b2a;--surface:#122436;--surface-2:#18304a;--ink:#e6edf3;--ink-2:#a9bccf;--ink-3:#8499ae;--line:#1f3247;--line-2:#2b4562;--accent:#6aaee8;--ouro:#d4af37;
 --neg-2:#3987e5;--neg-1:#1c4f8f;--neu:#2e4560;--pos-1:#8f3534;--pos-2:#e66767;--aviso:#e0a040;--sombra:0 1px 2px rgba(0,0,0,.3)}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 Inter,system-ui,-apple-system,"Segoe UI",sans-serif;-webkit-font-smoothing:antialiased}
h1,h2,.serif{font-family:Newsreader,Georgia,serif;font-weight:600;letter-spacing:-.01em}
h1{font-size:2.5rem;line-height:1.1;margin:.25rem 0 .7rem}h2{font-size:1.5rem;margin:0 0 .4rem}h3{font-size:.9375rem;margin:1.2rem 0 .4rem}
p{margin:.4rem 0 .9rem}a{color:var(--accent)}
.kicker{font-size:.75rem;font-weight:600;letter-spacing:.08em;text-transform:uppercase;color:var(--ouro)}
.muted{color:var(--ink-2)}.fraco{color:var(--ink-3)}.pequeno{font-size:.8125rem}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.site-topo{background:var(--bg);border-bottom:1px solid var(--line)}
.site-in{max-width:1200px;margin:0 auto;padding:12px 16px;display:flex;align-items:center;gap:22px}
.site-marca{font-family:Newsreader,Georgia,serif;font-size:1.3rem;font-weight:600;letter-spacing:-.01em;color:var(--ink);text-decoration:none;flex:none}
.site-topo nav.site-menu{display:flex;flex-wrap:nowrap;justify-content:flex-start;gap:2px;padding:0;margin:0;border:0;font-size:.875rem;overflow-x:auto;scrollbar-width:none}
.site-topo .site-menu a{margin:0;padding:6px 10px;color:var(--ink-2);font-weight:500;text-decoration:none;white-space:nowrap}
.site-topo .site-menu a:hover{color:var(--ink)}.site-topo .site-menu a[aria-current]{color:var(--ink);box-shadow:inset 0 -2px 0 var(--ouro)}
.site-acoes{margin-left:auto;display:flex;gap:8px;align-items:center;flex:none}.site-acoes .idioma{position:static}
.site-tema{width:32px;height:32px;display:inline-grid;place-items:center;border-radius:8px;border:1px solid var(--line-2);background:var(--surface);color:var(--ink-2);padding:0;font-size:.9rem;cursor:pointer}
footer.site-rodape{margin-top:72px;padding:0;border-top:1px solid var(--line);font-size:.8125rem;color:var(--ink-3)}
.site-rodape .site-in{display:grid;grid-template-columns:auto 1fr;gap:6px 32px;padding:24px 16px 40px;align-items:start}
.site-rodape .site-marca{font-size:1.1rem}.site-rodape p{margin:0}.site-rodape .links{justify-self:end}.site-rodape .links a{margin:0 0 0 1.25rem}
.site-rodape .aviso{grid-column:1/-1;max-width:720px}
@media (max-width:700px){.site-in{flex-wrap:wrap;gap:4px 12px;padding:10px 12px}.site-topo nav.site-menu{order:3;flex:1 1 100%;margin:0 -10px}.site-rodape .site-in{grid-template-columns:1fr}.site-rodape .links{justify-self:start}.site-rodape .links a{margin:0 1.1rem 0 0}}
.linha-abas{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px 16px;margin:22px 0 0}
.linha-abas .data-topo{margin:0}
.icone{width:34px;height:34px;display:inline-grid;place-items:center;border-radius:8px;border:1px solid var(--line-2);background:var(--surface);padding:0;color:var(--ink-2);cursor:pointer;font:inherit}
main{max-width:1180px;margin:0 auto;padding:40px 16px 80px}
.educ{background:var(--surface-2);border-left:3px solid var(--accent);border-radius:10px;padding:12px 14px;font-size:.88rem;color:var(--ink-2);margin:14px 0 0;max-width:980px}.educ b{color:var(--ink)}
.dek{color:var(--ink-2);font-size:1.05rem;max-width:760px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:14px;margin:28px 0 0}
.tile{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:16px 18px;box-shadow:var(--sombra)}.tile span{display:block;font-size:.68rem;font-weight:600;letter-spacing:.04em;text-transform:uppercase;color:var(--ink-3)}
.tile b{display:block;font-size:1.55rem;font-family:var(--mono);font-weight:500;letter-spacing:-.02em;font-variant-numeric:tabular-nums;margin-top:4px}.tile small{display:block;color:var(--ink-3);font-size:.75rem;line-height:1.45;margin-top:4px}
.painel{background:var(--surface);border:1px solid var(--line);border-radius:12px;box-shadow:var(--sombra);overflow:hidden}
section{margin-top:48px}
#hist{width:100%;display:block}
.filtros{display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:10px 12px;border-bottom:1px solid var(--line)}
.filtros input[type=search]{flex:1;min-width:200px;max-width:340px}.espaco{flex:1}
select,input,button{font:inherit;font-size:.875rem;color:var(--ink);background:var(--bg);border:1px solid var(--line-2);border-radius:10px;padding:.4rem .65rem;min-height:36px}
button{cursor:pointer;background:var(--surface-2)}
.chk{display:inline-flex;gap:6px;align-items:center;font-size:.8125rem;color:var(--ink-2);cursor:pointer}
.tabela{overflow:auto;max-height:calc(100vh - 200px)}
td{font-family:var(--mono);font-size:.78rem}td.t{font-family:inherit;font-size:.8125rem}
table{border-collapse:collapse;width:100%;font-size:.8125rem;font-variant-numeric:tabular-nums}
th,td{padding:.45rem .6rem;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
td.t,th.t{text-align:left}
th{font-weight:600;color:var(--ink-2);background:var(--surface-2);position:sticky;top:0;cursor:pointer;user-select:none;z-index:1}
tbody tr[data-cnpj]{cursor:pointer}tbody tr:hover{background:var(--surface-2)}
.nome{max-width:300px;overflow:hidden;text-overflow:ellipsis;display:inline-block;vertical-align:bottom}
.badge{display:inline-flex;align-items:center;gap:5px;font-size:.75rem}.badge i{width:9px;height:9px;border-radius:50%;display:inline-block}
.av{color:var(--aviso);font-weight:700}
.vazio{padding:16px 12px;margin:0;color:var(--ink-2)}
.metodo li{margin-bottom:.5rem;color:var(--ink-2)}.metodo b{color:var(--ink)}
footer{margin-top:48px;font-size:.8125rem;color:var(--ink-3);border-top:1px solid var(--line);padding-top:16px}
.tip{position:fixed;pointer-events:none;background:var(--surface);color:var(--ink);border:1px solid var(--line-2);border-radius:8px;padding:8px 10px;font-size:.8125rem;display:none;z-index:60;box-shadow:0 6px 24px rgba(0,0,0,.14)}
/* ficha lateral */
.fundo{position:fixed;inset:0;background:rgba(0,0,0,.32);z-index:40;opacity:0;pointer-events:none;transition:opacity .2s}
body.aberta .fundo{opacity:1;pointer-events:auto}
.gaveta{position:fixed;top:0;right:0;bottom:0;width:min(560px,100vw);background:var(--surface);border-left:1px solid var(--line-2);z-index:41;display:flex;flex-direction:column;transform:translateX(102%);transition:transform .25s ease;box-shadow:-14px 0 36px rgba(0,0,0,.14)}
.gaveta[hidden]{display:none}body.aberta .gaveta{transform:none}
.gav-topo{display:flex;gap:10px;align-items:flex-start;padding:16px 18px 10px;border-bottom:1px solid var(--line)}
.gav-topo h2{font-size:1.4rem;line-height:1.2;margin:.1rem 0}.gav-corpo{overflow-y:auto;padding:12px 18px 40px;flex:1}
.grade{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1px;background:var(--line);border:1px solid var(--line);border-radius:8px;overflow:hidden}
.grade div{background:var(--surface);padding:10px 12px}.grade small{display:block;color:var(--ink-2);font-size:.75rem}.grade b{font-size:1.15rem;font-variant-numeric:tabular-nums}
.grade em{display:block;font-style:normal;font-size:.75rem;color:var(--ink-3)}
.avisos{border:1px solid var(--aviso);border-radius:8px;padding:10px 12px;margin:12px 0;font-size:.8125rem;color:var(--ink-2)}
.avisos b{color:var(--aviso)}
#contrib{width:100%;display:block}
.gav-corpo td.t{white-space:normal}.gav-corpo th,.gav-corpo td{padding:.4rem .5rem}
/* botão i do glossário */
.info{display:inline-grid;place-items:center;position:relative;width:15px;height:15px;margin:0 0 0 5px;padding:0;border:1px solid var(--ink-3);border-radius:50%;background:none;color:var(--ink-3);font:italic 600 10px/1 Georgia,serif;text-transform:none;vertical-align:1px;cursor:help}
.info::after{content:'';position:absolute;inset:-7px}.info:hover,.info:focus-visible{color:var(--accent);border-color:var(--accent)}
.info-pop{position:fixed;z-index:70;display:none;max-height:calc(100vh - 16px);overflow:auto;background:var(--surface);color:var(--ink);border:1px solid var(--line-2);border-radius:10px;padding:10px 12px;font-size:.8125rem;line-height:1.5;box-shadow:0 10px 30px rgba(0,0,0,.18)}
.info-pop b{display:block;font-size:.875rem}.info-pop p{margin:.35rem 0 0}
.eqs{background:var(--surface-2);border-radius:8px;padding:4px 10px;margin:.5rem 0;overflow-x:auto}.eqs .katex-display{margin:.45rem 0}
.passos{margin:.4rem 0;padding-left:1.2rem}.passos li{margin:.15rem 0}
.formula{display:block;font-family:ui-monospace,Consolas,monospace;font-size:.75rem;background:var(--surface-2);border-radius:6px;padding:6px 8px;margin:.4rem 0}
.glossario{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:4px 28px;margin:0}
.glossario div{padding:.6rem 0;border-bottom:1px solid var(--line)}.glossario dt{font-weight:600;font-size:.875rem}.glossario dd{margin:.15rem 0 0;font-size:.8125rem;color:var(--ink-2)}
.abas{display:flex;flex-wrap:wrap;gap:6px;margin:0;padding:0;border:0;font-size:.82rem}
.abas a{padding:5px 12px;border-radius:999px;border:1px solid var(--line-2);background:var(--bg);color:var(--ink-2);font-weight:500;text-decoration:none;margin:0}.abas a:hover{border-color:var(--accent);color:var(--accent)}
.abas a[aria-current]{background:var(--accent);border-color:var(--accent);color:var(--surface)}
@media (max-width:760px){h1{font-size:2rem}.tiles{grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}.tile{padding:12px 14px}.gaveta{width:100vw}.nome{max-width:170px}}
@media (prefers-reduced-motion:reduce){*{transition:none !important}}
"""

HTML = """<!doctype html>
<html lang="pt-BR" data-estilo="terminal">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qualidade Contábil · M-Score, accrual ratio e Z-Score</title>
<meta name="description" content="Projeto educacional: M-Score de Beneish (risco de manipulação de resultados), accrual ratio (quanto do lucro virou caixa) e Z-Score de Altman (risco de insolvência) das companhias abertas não financeiras, com os últimos 12 meses de demonstrações entregues à CVM.">
__ALT__
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Inter:wght@400;500;600;700&family=Newsreader:opsz,wght@6..72,500;6..72,600&display=swap" rel="stylesheet">
<style>__CSS__</style>
<script>try{document.documentElement.dataset.theme=localStorage.getItem('tema')||'dark'}catch(e){document.documentElement.dataset.theme='dark'}</script>
</head>
<body>
<header class="site-topo"><div class="site-in"><a class="site-marca" href="/">Alisson Prata</a><nav class="site-menu" aria-label="Seções"><a href="/artigos">Artigos</a><a href="/grafo-credito">Grafo de Crédito</a><a href="/qualidade/" aria-current="page">Qualidade dos Lucros</a><a href="/calculadora">Calculadora</a><a href="/regimes">Regimes</a><a href="https://mercado.alissonprata.io/">Mercado</a></nav><div class="site-acoes"><button id="tema" class="site-tema" type="button" aria-label="Alternar tema claro ou escuro" title="Tema claro ou escuro">◐</button><script>document.getElementById('tema').addEventListener('click',()=>{const r=document.documentElement;r.dataset.theme=r.dataset.theme==='dark'?'light':'dark';try{localStorage.setItem('tema',r.dataset.theme)}catch(e){}})</script><!--idioma--></div></div></header>
<main>
<div class="kicker">Qualidade contábil · companhias abertas não financeiras</div>
<h1>M-Score, accrual ratio e Z-Score</h1>
<p class="dek">Três leituras das mesmas demonstrações financeiras. O <b>M-Score de Beneish</b> (1999) estima a probabilidade de manipulação de resultados a partir de oito índices contábeis. O <b>accrual ratio</b> mede quanto do lucro virou caixa nas operações: quanto mais alto, mais o lucro depende de lançamentos ainda não recebidos, como vendas a prazo e estoques. O <b>Z-Score de Altman</b>, na versão para mercados emergentes, mede o risco de insolvência a partir de capital de giro, lucros retidos, rentabilidade operacional e alavancagem. Tudo com os últimos 12 meses de demonstrações que as companhias entregam à CVM (ITR trimestral somada à DFP anual). <span id="dekAnos"></span></p>
<div class="educ" role="note"><b>Projeto educacional e pessoal, sem fim comercial.</b> O modelo é uma triagem estatística, não uma acusação: M-Score acima do limiar não significa fraude, e o cálculo pode conter erros de dado ou de mapeamento de contas. Nada aqui é recomendação de investimento.</div>

<div class="linha-abas"><nav class="abas" aria-label="Universo"><a href="/qualidade/" aria-current="page">Empresas · Qualidade Contábil</a><a href="/qualidade/bancos/">Bancos · CAMELS</a></nav><p class="pequeno fraco data-topo"><span id="topoData">carregando…</span> · <a href="#metodo">Método e limites</a></p></div>
<div class="tiles" id="tiles"></div>

<section id="distribuicao">
<h2>Distribuição do M-Score <button type="button" class="info" data-info="mscore">i</button></h2>
<p class="muted pequeno">Cada barra conta as empresas numa faixa de 0,25 de M-Score (com o filtro "só com dado completo" da tabela). À direita da linha tracejada (limiar de −1,78), o modelo classifica como possível manipuladora. Clique numa barra para filtrar a tabela.</p>
<div class="painel" style="padding:8px 6px"><svg id="hist" role="img" aria-label="Histograma do M-Score das empresas"></svg></div>
</section>

<section id="empresas">
<h2>Empresas</h2>
<p class="muted pequeno">Clique numa linha para ver os oito índices e a formação do M-Score, a conta do accrual ratio, os quatro componentes do Z-Score e os números de base. Por padrão a tabela esconde as empresas com dado a conferir; desmarque "só com dado completo" para vê-las. O símbolo ⚠ indica dado a conferir: índice fora da faixa usual, índice neutralizado ou exercício substituído.</p>
<div class="painel">
<div class="filtros">
<input id="fBusca" type="search" placeholder="Buscar empresa, ticker ou CNPJ" aria-label="Buscar empresa">
<select id="fSetor" aria-label="Setor"><option value="">Todos os setores</option></select>
<select id="fAlerta" aria-label="Nível de alerta"><option value="">Todos os alertas</option><option>Crítico</option><option>Alto Risco</option><option>Atenção</option><option>Normal</option></select>
<select id="fZona" aria-label="Zona do Z-Score"><option value="">Todas as zonas do Z-Score</option><option>Segura</option><option>Cinzenta</option><option>Risco</option></select>
<label class="chk"><input type="checkbox" id="fAcima"> só acima do limiar</label>
<label class="chk"><input type="checkbox" id="fCompleto" checked> só com dado completo</label>
<label class="chk" id="fEventoRot" hidden><input type="checkbox" id="fEvento"> com evento nos documentos</label>
<span class="espaco"></span><span id="fInfo" class="pequeno fraco" aria-live="polite"></span><button id="fLimpar" hidden>Limpar filtros</button>
</div>
<div class="tabela"><table id="tab"><thead><tr>
<th class="t" data-k="nome">Empresa</th><th class="t" data-k="setor">Setor</th>
<th data-k="mscore">M-Score <button type="button" class="info" data-info="mscore">i</button></th>
<th class="t" data-k="alerta">Alerta <button type="button" class="info" data-info="alerta">i</button></th>
<th data-k="accrual">Accrual ratio <button type="button" class="info" data-info="accrual">i</button></th>
<th class="t" data-k="qualidade">Qualidade dos lucros <button type="button" class="info" data-info="qualidade">i</button></th>
<th data-k="zscore">Z-Score <button type="button" class="info" data-info="zscore">i</button></th>
<th class="t" data-k="flags">Principal sinal</th><th data-k="nev">Eventos <button type="button" class="info" data-info="jev">i</button></th></tr></thead><tbody></tbody></table>
<p id="vazio" class="vazio" hidden>Nenhuma empresa com esses filtros.</p></div>
</div>
<p class="pequeno fraco" id="semDados"></p>
</section>

<section id="metodo">
<h2>Método e limites</h2>
<ul class="metodo pequeno">
<li><b>Dados.</b> Últimos 12 meses (LTM), montados com as demonstrações trimestrais (ITR) e anuais (DFP) consolidadas do Portal de Dados Abertos da CVM: resultado e caixa somam o exercício anual anterior e o acumulado do ano, menos o acumulado do mesmo período do ano anterior; as contas de balanço são as do fim do trimestre. A comparação é com os 12 meses encerrados um ano antes. Assim os índices mantêm a escala anual em que o modelo foi estimado, sem efeito de sazonalidade, e o cálculo avança a cada trimestre. O trimestre de referência é o mais recente que a maioria das companhias já entregou; a ITR é revisada pelo auditor, não auditada como a DFP. Universo: as companhias abertas ativas classificadas como não financeiras no cadastro da CVM (bancos, seguradoras e similares ficam de fora, porque o modelo foi estimado para empresas industriais e comerciais).</li>
<li><b>Modelo.</b> M-Score de oito variáveis de Beneish (1999), com os coeficientes do artigo original e limiar de −1,78: acima dele, a empresa é classificada como possível manipuladora.</li>
<li><b>Qualidade dos lucros.</b> Accrual ratio = (lucro líquido − fluxo de caixa operacional) ÷ ativo total médio. O accrual normal não é zero: a depreciação reduz o lucro sem sair do caixa, e cada setor tem o seu ciclo de capital de giro. Por isso a régua é a distância até a mediana do setor no mesmo período (modelo de setor de Dechow e Sloan, 1991, avaliado em Dechow, Sloan e Sweeney, 1995), em módulo: lucro muito acima do caixa e muito abaixo dele contam igual, porque um accrual muito negativo pode ser baixa contábil ou provisão que libera lucro mais tarde (big bath). Desvio abaixo de 0,05 é qualidade alta; de 0,05 até 0,10, moderada; a partir de 0,10, baixa. A mediana usa as empresas com dado completo; setor com menos de 10 delas usa a mediana da amostra toda. O nível de alerta combina essa leitura com o M-Score.</li>
<li><b>Dado ausente.</b> Quando uma conta não é encontrada, o coletor usa zero; quando um índice não pode ser calculado ou sai negativo, ele vira 1 (neutro). Sem ITR do trimestre de referência, a empresa usa os 12 meses até o trimestre anterior, e assim até o último exercício anual; no caminho anual, quando o exercício pedido não existe, o coletor usa o mais próximo. Índices fora de uma faixa larga (acima de 10 ou abaixo de 0,1; TATA além de ±1) também são marcados, porque costumam indicar conta mapeada errado ou ano atípico. As fichas mostram esses casos com ⚠, e o filtro "só com dado completo" os exclui.</li>
<li><b>Z-Score de Altman.</b> Versão para mercados emergentes (Altman, Hartzell e Peck, 1995; Altman, 2005), que usa só dados contábeis: capital de giro, lucros retidos (reservas de lucros mais lucros ou prejuízos acumulados), EBIT (resultado antes do resultado financeiro e dos tributos) e patrimônio líquido sobre o passivo total, todos do período atual (EBIT dos últimos 12 meses, balanço do fim do trimestre). EM score = 6,56·X1 + 3,26·X2 + 6,72·X3 + 1,05·X4 + 3,25. Acima de 5,85, zona segura; de 4,35 a 5,85, cinzenta; abaixo de 4,35, risco. Mede risco de insolvência, não manipulação: complementa o M-Score e não entra no nível de alerta. As réguas vêm de empresas americanas e de títulos de mercados emergentes, não de uma amostra brasileira.</li>
<li><b>O que o modelo não mede.</b> Mudança de norma contábil, reorganização societária, setores com ciclo próprio e o contexto de cada empresa. O modelo foi estimado com empresas americanas dos anos 1980 e 1990; aplicado ao Brasil, é uma triagem, não um diagnóstico.</li>
<li><b>Eventos nos documentos (JEV).</b> O modelo System One da TypeSafe faz uma triagem pelo título dos fatos relevantes e comunicados ao mercado dos últimos 12 meses e, nos que o título aponta algum evento, lê o texto do documento para indicar se tratam de reapresentação de demonstrações, auditoria, saída de diretor financeiro ou de RI, investigação, reestruturação de dívida ou mudança de política contábil. Só entram classificações com confiança de pelo menos 0,8; títulos genéricos não são enviados. Documento só com imagem, sem texto extraível, fica com a classificação pelo título. É informação complementar: não altera o M-Score nem o nível de alerta.</li>
<li><b>Referência.</b> Beneish, M. D. (1999). The Detection of Earnings Manipulation. Financial Analysts Journal, 55(5), 24 a 36.</li>
</ul>
<h3>Glossário</h3>
<dl id="glossario" class="glossario"></dl>
</section>

<footer><p id="rodape"></p>Fonte: CVM, Portal de Dados Abertos (cadastro de companhias abertas, ITR e DFP). Projeto educacional de <a href="https://www.alissonprata.io/">Alisson Prata</a>; código em <a href="https://github.com/alissondpoliveira/Evaluating-Quality-of-Financial-Reports">GitHub</a>. Não constitui recomendação de investimento.</footer>
</main>
<footer class="site-rodape"><div class="site-in"><a class="site-marca" href="/">Alisson Prata</a><p class="links"><a href="https://www.linkedin.com/in/alissonpoliveira">LinkedIn</a><a href="https://github.com/alissondpoliveira">GitHub</a><a href="https://alissonoliveiracfp.substack.com/">Assinar no Substack</a><a href="https://www.linkedin.com/newsletters/financial-syntax-7449592226130874368/">Assinar no LinkedIn</a></p><p class="aviso">Conteúdo de estudo e opinião pessoal, sem vínculo institucional. Nada aqui é recomendação de investimento.</p></div></footer>
<div id="fundo" class="fundo"></div>
<aside id="gaveta" class="gaveta" role="dialog" aria-labelledby="gTitulo" hidden>
<div class="gav-topo"><div id="gCab" style="flex:1;min-width:0"></div><button id="gFechar" class="icone" aria-label="Fechar a ficha">✕</button></div>
<div id="gCorpo" class="gav-corpo"></div>
</aside>
<div id="tip" class="tip"></div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/d3/7.9.0/d3.min.js"></script>
<script>__JS__</script>
</body>
</html>
"""

JS = r"""
const fmt = (v, c=2) => v==null||isNaN(v) ? '–' : Number(v).toLocaleString('pt-BR',{minimumFractionDigits:c,maximumFractionDigits:c}).replace('-', '−');
const EN = document.documentElement.lang === 'en';
const MES = EN ? ['','Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'] : ['','jan','fev','mar','abr','mai','jun','jul','ago','set','out','nov','dez'];
const mesAno = s => MES[+s.slice(5,7)]+'/'+s.slice(0,4);
const perLongo = p => p.ltm ? '12 meses até '+mesAno(p.fim)+' contra 12 meses até '+mesAno(p.fim_ant) : 'exercício '+p.fim.slice(0,4)+' contra '+p.fim_ant.slice(0,4);
const perCurto = (p, ant) => { const s = ant ? p.fim_ant : p.fim; return p.ltm ? '12m até '+mesAno(s) : s.slice(0,4); };
const maiusc = t => t.charAt(0).toUpperCase()+t.slice(1);
const esc = t => String(t ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/"/g,'&quot;');
const mi = v => v==null ? null : v/1e3; // contas da CVM em R$ mil → R$ milhões
const semA = t => String(t||'').normalize('NFD').replace(/[̀-ͯ]/g,'').toLowerCase();
const tip = document.getElementById('tip');
const mostrar = (e, h) => { tip.innerHTML = h; tip.style.display = 'block'; mover(e); };
const mover = e => { tip.style.left = Math.min(e.clientX+14, innerWidth-tip.offsetWidth-8)+'px'; tip.style.top = (e.clientY+14)+'px'; };
const esconder = () => tip.style.display = 'none';
const COR_ALERTA = {'Crítico':'var(--pos-2)','Alto Risco':'var(--pos-1)','Atenção':'var(--aviso)','Normal':'var(--neu)'};
const ORDEM_ALERTA = {'Crítico':3,'Alto Risco':2,'Atenção':1,'Normal':0};
// Altman Z''-Score de mercados emergentes (ver src/advisor_brain_fsa/altman_zscore.py)
const COR_ZONA = {'Segura':'var(--neg-2)','Cinzenta':'var(--aviso)','Risco':'var(--pos-2)'};
const ZONA_TXT = {'Segura':'Zona segura','Cinzenta':'Zona cinzenta','Risco':'Zona de risco'};
const NOMES_Z = {x1:'Capital de giro ÷ ativo total', x2:'Lucros retidos ÷ ativo total', x3:'EBIT ÷ ativo total', x4:'Patrimônio líquido ÷ passivo total'};
const NOMES ={dsri:'Dias de vendas em recebíveis', gmi:'Margem bruta', aqi:'Qualidade dos ativos', sgi:'Crescimento das vendas', depi:'Depreciação', sgai:'Despesas de vendas, gerais e administrativas', lvgi:'Alavancagem', tata:'Accruals totais sobre ativos'};
const SINAL = {dsri:'recebíveis crescem mais rápido que a receita', gmi:'margem bruta em queda', aqi:'mais ativos de difícil realização', sgi:'crescimento de vendas acelerado', depi:'depreciação desacelerando', sgai:'despesas de vendas e administrativas crescendo acima da receita', lvgi:'alavancagem em alta', tata:'lucro acima do caixa operacional'};
const CAMPOS = [['revenues','Receita líquida'],['cost_of_goods_sold','Custo dos produtos vendidos'],['sales_general_admin_expenses','Despesas de vendas, gerais e administrativas'],['receivables','Contas a receber'],['total_assets','Ativo total'],['current_assets','Ativo circulante'],['pp_and_e','Imobilizado'],['securities','Títulos e aplicações'],['total_long_term_debt','Dívida de longo prazo'],['current_liabilities','Passivo circulante'],['depreciation','Depreciação e amortização'],['net_income','Lucro líquido'],['cash_from_operations','Caixa das operações'],['ebit','EBIT (resultado antes do financeiro e dos tributos)'],['shareholders_equity','Patrimônio líquido'],['retained_earnings','Lucros retidos (reservas de lucros e lucros ou prejuízos acumulados)']];

// glossário: o "i" ao lado de cada número
const GLOSS = {
  mscore:{t:'M-Score de Beneish', d:'Combinação linear de oito índices contábeis, estimada por Beneish (1999) com empresas que manipularam resultados e empresas de controle. Quanto maior, mais o perfil contábil da empresa se parece com o das manipuladoras.', fx:['M = -4{,}84 + 0{,}920\\,DSRI + 0{,}528\\,GMI + 0{,}404\\,AQI + 0{,}892\\,SGI + 0{,}115\\,DEPI - 0{,}172\\,SGAI + 4{,}679\\,TATA - 0{,}327\\,LVGI'], l:'Acima de −1,78, o modelo classifica como possível manipuladora. É triagem estatística: aponta onde olhar, não prova nada.'},
  limiar:{t:'Limiar de −1,78', d:'Ponto de corte usado por Beneish para separar possíveis manipuladoras das demais, que equilibra os erros de classificação na amostra original.', l:'Empresas logo acima ou logo abaixo do limiar têm perfil parecido; a fronteira não é nítida.'},
  dsri:{t:'DSRI: índice de dias de vendas em recebíveis', d:'Compara o peso das contas a receber sobre a receita neste ano com o do ano anterior.', fx:['DSRI = \\frac{Receb_t / Receita_t}{Receb_{t-1} / Receita_{t-1}}'], l:'Acima de 1, os recebíveis cresceram mais que a receita: pode ser venda antecipada ou crédito mais frouxo.'},
  gmi:{t:'GMI: índice de margem bruta', d:'Margem bruta do ano anterior dividida pela deste ano.', fx:['GMI = \\frac{MB_{t-1}}{MB_t}, \\quad MB = \\frac{Receita - CPV}{Receita}'], l:'Acima de 1, a margem caiu: empresa sob pressão tem mais incentivo para ajustar resultado.'},
  aqi:{t:'AQI: índice de qualidade dos ativos', d:'Peso dos ativos que não são circulantes nem imobilizado (por exemplo, intangíveis e custos diferidos) neste ano contra o anterior.', fx:['AQI = \\frac{1 - (AC_t + Imob_t)/AT_t}{1 - (AC_{t-1} + Imob_{t-1})/AT_{t-1}}'], l:'Acima de 1, cresceu a parte do ativo de realização mais incerta, onde é mais fácil capitalizar custos.'},
  sgi:{t:'SGI: índice de crescimento das vendas', d:'Receita deste ano dividida pela do ano anterior.', fx:['SGI = \\frac{Receita_t}{Receita_{t-1}}'], l:'Crescimento não é manipulação, mas empresas em expansão acelerada sofrem mais pressão para manter o ritmo.'},
  depi:{t:'DEPI: índice de depreciação', d:'Taxa de depreciação do ano anterior dividida pela deste ano.', fx:['DEPI = \\frac{d_{t-1}}{d_t}, \\quad d = \\frac{Deprec}{Deprec + Imob}'], l:'Acima de 1, a empresa está depreciando mais devagar, o que aumenta o lucro.'},
  sgai:{t:'SGAI: índice de despesas de vendas, gerais e administrativas', d:'Peso dessas despesas sobre a receita neste ano contra o anterior.', fx:['SGAI = \\frac{SGA_t / Receita_t}{SGA_{t-1} / Receita_{t-1}}'], l:'No modelo original o coeficiente é negativo; o projeto marca como sinal quando o índice sobe acima da referência.'},
  lvgi:{t:'LVGI: índice de alavancagem', d:'Dívida total (passivo circulante mais dívida de longo prazo) sobre o ativo, neste ano contra o anterior.', fx:['LVGI = \\frac{(PC_t + DLP_t)/AT_t}{(PC_{t-1} + DLP_{t-1})/AT_{t-1}}'], l:'Alavancagem crescente aproxima a empresa de covenants de dívida. No modelo original o coeficiente é negativo.'},
  tata:{t:'TATA: accruals totais sobre ativos', d:'Parte do lucro que não virou caixa operacional, em relação ao ativo.', fx:['TATA = \\frac{LL_t - FCO_t}{AT_t}'], l:'É o índice de maior peso no modelo: lucro muito acima do caixa é o sinal mais forte de resultado contábil agressivo.'},
  accrual:{t:'Accrual ratio', d:'Quanto do lucro dos últimos 12 meses não passou pelo caixa das operações, medido contra o tamanho da empresa (ativo total médio das duas datas). A diferença entre lucro e caixa são os accruals: receitas e despesas reconhecidas pelo regime de competência antes de virarem dinheiro, como vendas a prazo, aumento de estoque ou provisões.', fx:['\text{Accruals} = LL_t - FCO_t','\text{Accrual ratio} = \frac{LL_t - FCO_t}{(AT_t + AT_{t-1})/2}'], p:['LL: lucro ou prejuízo consolidado do período na DRE (conta 3.11).','FCO: caixa líquido das atividades operacionais na DFC (conta 6.01).','AT: ativo total no balanço (conta 1), média do fim do período atual e do anterior.'], l:'Negativo: o caixa operacional superou o lucro, o que é o comum (a depreciação entra no lucro e não no caixa); a mediana do mercado fica abaixo de zero. Positivo e alto: parte relevante do lucro ainda está em contas a receber, estoques ou outros lançamentos. Muito negativo também chama atenção: pode ser baixa contábil ou provisão grande. Por isso a qualidade se lê pela distância até a mediana do setor, não pelo sinal. A ficha de cada empresa mostra a conta com os números dela.'},
  setor:{t:'Posição no setor', d:'Percentil da empresa entre as companhias do mesmo setor com dado completo neste período: p50 é a mediana do setor, p90 quer dizer que 90% das empresas do setor têm valor menor. Setor com menos de 10 empresas usa a amostra toda. Nos índices do M-Score é só exibição: o sinal e o M-Score seguem as réguas fixas. A qualidade dos lucros usa a mediana do setor como referência.', l:'As réguas fixas vêm da amostra de Beneish (empresas americanas, décadas de 1980 e 1990) e valem igual para todos os setores. O percentil mostra se o valor é comum no setor no Brasil: incorporadoras, por exemplo, reconhecem lucro antes de receber, e accrual alto é frequente entre elas.'},
  qualidade:{t:'Qualidade dos lucros', d:'Classe atribuída à distância entre o accrual ratio da empresa e a mediana do setor. A ideia vem de Sloan (1996): o componente do lucro que não é caixa tende a se reverter nos anos seguintes. A referência no setor é o modelo de setor (Dechow e Sloan, 1991; Dechow, Sloan e Sweeney, 1995): a mediana estima o accrual normal, e o que sobra é o accrual discricionário, lido em módulo (Becker et al., 1998).', fx:['\\text{Desvio} = AR_{empresa} - \\text{mediana}(AR_{setor})'], p:['Calcula o accrual ratio: lucro líquido menos caixa das operações, sobre o ativo total médio.','Subtrai a mediana do accrual ratio do setor no mesmo período (empresas com dado completo; setor com menos de 10 empresas usa a amostra toda).','Classifica pelo módulo do desvio: abaixo de 0,05 é alta; de 0,05 até 0,10 é moderada; a partir de 0,10 é baixa.','Junta com o M-Score no nível de alerta: qualidade baixa leva a Atenção ou, acima do limiar, a Crítico.'], l:'Desvio positivo: lucro mais acima do caixa do que é normal no setor (resultado apoiado em lançamentos que ainda não viraram dinheiro). Desvio negativo: lucro mais abaixo do caixa do que o normal (baixa contábil, provisão grande ou despesa antecipada, que podem inflar lucros futuros). Empresa crescendo rápido, com mais capital de giro, ou ano com evento não recorrente pode cair em baixa sem nada de errado; a classe indica onde olhar, não conclui.'},
  alerta:{t:'Nível de alerta', d:'Combina o M-Score com a qualidade dos lucros (desvio do accrual ratio até a mediana do setor).', l:'Crítico: acima do limiar e com qualidade baixa. Alto risco: acima do limiar. Atenção: abaixo do limiar, mas com qualidade baixa. Normal: nenhum dos dois.'},
  jev:{t:'Eventos nos documentos (JEV)', d:'Fatos relevantes e comunicados ao mercado dos últimos 12 meses que o JEV (modelo System One da TypeSafe) classificou, pelo texto do documento, como um evento que a análise forense costuma cruzar com o M-Score: reapresentação de demonstrações, auditoria, saída de diretor financeiro ou de RI, investigação, reestruturação de dívida ou mudança de política contábil.', l:'Só aparecem classificações com confiança de pelo menos 0,8. Não altera o M-Score. É um apontamento para ler o documento original, não uma conclusão.'},
  zscore:{t:'Z-Score de Altman (mercados emergentes)', d:'Risco de insolvência a partir de quatro índices contábeis. É a versão de Altman para empresas fora da indústria e de países emergentes: troca o valor de mercado das ações pelo patrimônio contábil e tira a receita, que varia muito entre setores. A constante de 3,25 alinha o resultado à escala de rating de títulos.', fx:['\\text{EM} = 6{,}56\\,X_1 + 3{,}26\\,X_2 + 6{,}72\\,X_3 + 1{,}05\\,X_4 + 3{,}25'], p:['X1: capital de giro (ativo circulante menos passivo circulante) sobre o ativo total.','X2: lucros retidos (reservas de lucros mais lucros ou prejuízos acumulados) sobre o ativo total.','X3: EBIT (DRE 3.05) sobre o ativo total.','X4: patrimônio líquido sobre o passivo total (ativo total menos patrimônio).'], l:'Acima de 5,85: zona segura. De 4,35 a 5,85: zona cinzenta. Abaixo de 4,35: zona de risco. Mede a chance de dificuldade financeira, não manipulação; empresa grande e alavancada costuma cair na zona cinzenta sem estar em apuros. Não entra no nível de alerta.'},
  zona:{t:'Zonas do Z-Score', d:'Faixas de Altman para o EM score: acima de 5,85, segura; de 4,35 a 5,85, cinzenta; abaixo de 4,35, risco. Correspondem a 2,60 e 1,10 na fórmula sem a constante.', l:'As faixas vêm de empresas americanas e de títulos de mercados emergentes, não de uma amostra brasileira: servem para ordenar e para comparar com o setor, não como probabilidade de default.'},
  x1:{t:'X1: capital de giro sobre o ativo', d:'Ativo circulante menos passivo circulante, dividido pelo ativo total.', fx:['X_1 = \\frac{AC - PC}{AT}'], l:'Negativo: as obrigações de curto prazo superam os ativos de curto prazo.'},
  x2:{t:'X2: lucros retidos sobre o ativo', d:'Reservas de lucros mais lucros ou prejuízos acumulados (BPP 2.03.04 e 2.03.05), divididos pelo ativo total.', fx:['X_2 = \\frac{\\text{Lucros retidos}}{AT}'], l:'Mede quanto do ativo foi financiado por lucro acumulado ao longo dos anos. Prejuízo acumulado deixa negativo; empresa jovem tende a ter X2 baixo.'},
  x3:{t:'X3: EBIT sobre o ativo', d:'Resultado antes do resultado financeiro e dos tributos (DRE 3.05), dividido pelo ativo total.', fx:['X_3 = \\frac{EBIT}{AT}'], l:'Rentabilidade operacional dos ativos, antes de juros e impostos. É o índice de maior peso.'},
  x4:{t:'X4: patrimônio sobre o passivo', d:'Patrimônio líquido (BPP 2.03) dividido pelo passivo total (ativo total menos patrimônio).', fx:['X_4 = \\frac{PL}{AT - PL}'], l:'Quanto o valor dos ativos pode cair antes de o patrimônio acabar. Na versão original de 1968 entrava o valor de mercado das ações.'},
  contrib:{t:'Formação do M-Score', d:'Cada barra é o coeficiente do índice multiplicado pelo valor do índice. Somadas à constante (−4,84), dão o M-Score.', fx:['M = -4{,}84 + \\sum_i \\beta_i \\, I_i'], l:'Mostra qual índice puxou o resultado. Um índice igual a 1 contribui com o próprio coeficiente.'},
};
let _katex = null;
const carregarKatex = () => _katex || (_katex = new Promise(res => {
  const l = document.createElement('link'); l.rel = 'stylesheet'; l.href = 'https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/katex.min.css'; document.head.appendChild(l);
  const s = document.createElement('script'); s.src = 'https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/katex.min.js'; s.onload = () => { res(true); montarGlossario(); }; s.onerror = () => res(false); document.head.appendChild(s); }));
const formula = g => g.fx ? (window.katex ? '<div class="eqs">'+g.fx.map(x => katex.renderToString(x, {displayMode:true, throwOnError:false})).join('')+'</div>' : g.fx.map(x => '<span class="formula">'+esc(x)+'</span>').join('')) : '';
const passos = g => g.p ? '<ol class="passos">'+g.p.map(x => '<li>'+x+'</li>').join('')+'</ol>' : '';
const infoBtn = k => '<button type="button" class="info" data-info="'+k+'" aria-label="O que é: '+GLOSS[k].t+'">i</button>';
function montarGlossario(){ document.getElementById('glossario').innerHTML = Object.values(GLOSS).map(g => '<div><dt>'+g.t+'</dt><dd>'+g.d+formula(g)+passos(g)+(g.l?'<span class="fraco">Como ler: '+g.l+'</span>':'')+'</dd></div>').join(''); }
(function(){
  const pop = document.createElement('div'); pop.className = 'info-pop'; pop.id = 'infoPop'; pop.setAttribute('role','tooltip'); document.body.appendChild(pop);
  let fixo = null, atual = null;
  function abrir(b){ const g = GLOSS[b.dataset.info]; if (!g) return; atual = b;
    pop.innerHTML = '<b>'+g.t+'</b><p>'+g.d+'</p>'+formula(g)+passos(g)+(g.l?'<p><span class="fraco">Como ler:</span> '+g.l+'</p>':'');
    pop.style.display = 'block'; const r = b.getBoundingClientRect(), w = Math.min(360, innerWidth-16); pop.style.width = w+'px';
    pop.style.left = Math.max(8, Math.min(r.left + r.width/2 - w/2, innerWidth - w - 8))+'px';
    const h = pop.offsetHeight; pop.style.top = (r.bottom+8+h <= innerHeight-8 ? r.bottom+8 : r.top-8-h >= 8 ? r.top-8-h : Math.max(8, innerHeight-h-8))+'px';
    if (g.fx && !window.katex) carregarKatex().then(ok => { if (ok && atual===b && pop.style.display==='block') abrir(b); }); }
  const fechar = () => { pop.style.display = 'none'; fixo = null; };
  document.addEventListener('mouseover', e => { const b = e.target.closest('.info'); if (b && !fixo) abrir(b); });
  document.addEventListener('mouseout', e => { const b = e.target.closest('.info'); if (b && !fixo && !b.contains(e.relatedTarget)) fechar(); });
  document.addEventListener('click', e => { const b = e.target.closest('.info'); if (b) { e.preventDefault(); e.stopPropagation(); if (fixo===b) fechar(); else { abrir(b); fixo = b; } return; } if (fixo && !e.target.closest('.info-pop')) fechar(); }, true);
  document.addEventListener('keydown', e => { if (e.key==='Escape' && pop.style.display==='block') { fechar(); e.stopPropagation(); } }, true);
  montarGlossario();
  if (location.hash==='#metodo') carregarKatex();
  document.querySelector('a[href="#metodo"]').addEventListener('click', () => carregarKatex());
})();

Promise.all([fetch('/qualidade/dados.json', {cache:'no-cache'}).then(r => r.json()), fetch('/qualidade/eventos.json', {cache:'no-cache'}).then(r => r.ok ? r.json() : null).catch(() => null)]).then(([d, ev]) => iniciar(d, ev)).catch(() => { document.getElementById('topoData').textContent = 'falha ao carregar os dados; recarregue a página'; });

function iniciar(D, EV){
  const EVE = (EV && EV.empresas) || {}, NOME_EV = {reapresentacao:'Reapresentação de demonstrações', auditoria:'Auditoria', saida_executivo:'Saída de executivo', investigacao:'Investigação ou sanção', reestruturacao_divida:'Reestruturação de dívida', politica_contabil:'Política contábil ou baixa'};
  const E = D.empresas, ok = E.filter(e => !e.erro && e.mscore!=null), lim = D.limiar;
  ok.forEach(e => e.nev = (EVE[e.cnpj]||[]).length);
  if (EV && EV.classificados) document.getElementById('fEventoRot').hidden = false;
  const completo = e => !e.avisos;
  // Posição no setor (só exibição): percentil entre as empresas com dado completo do mesmo setor;
  // setor com menos de 10 empresas usa a amostra toda.
  const MIN_SETOR = 10, base = ok.filter(e => completo(e) && e.indices && e.accrual != null);
  const porSetor = d3.group(base, e => e.setor);
  const grupoDe = e => (porSetor.get(e.setor) || []).length >= MIN_SETOR ? {nome: e.setor, lista: porSetor.get(e.setor)} : {nome: 'amostra toda', lista: base};
  const valor = (e, k) => k === 'accrual' ? e.accrual : k === 'zscore' ? (e.zscore ? e.zscore.em : null) : k in NOMES_Z ? (e.zscore ? e.zscore.x[k] : null) : e.indices[k];
  function posicao(e, k){ const g = grupoDe(e), v = valor(e, k); if (v == null) return null;
    const vs = g.lista.map(x => valor(x, k)).filter(x => x != null).sort((a, b) => a - b);
    const abaixo = vs.filter(x => x < v).length, iguais = vs.filter(x => x === v).length;
    return {p: Math.round(100 * (abaixo + iguais / 2) / vs.length), med: d3.median(vs), n: vs.length, grupo: g.nome}; }
  const pTxt = q => q ? 'p'+q.p+' <span class="fraco">('+esc(q.grupo)+', '+q.n+')</span>' : '–';
  const PER = D.periodo || {fim: D.exercicio+'-12-31', fim_ant: (D.exercicio-1)+'-12-31', ltm: false}, P = e => e.periodo || PER;
  document.getElementById('topoData').textContent = perLongo(PER)+' · atualizado '+D.gerado_em;
  document.getElementById('dekAnos').textContent = maiusc(perLongo(PER))+'.';
  document.getElementById('rodape').textContent = maiusc(perLongo(PER))+'. Dados gerados em '+D.gerado_em+' (horário de Brasília).';
  const acima = ok.filter(e => e.mscore > lim);
  document.getElementById('tiles').innerHTML = [
    ['Empresas calculadas', ok.length, 'de '+E.length+' não financeiras ativas'],
    ['M-Score acima do limiar', acima.length, fmt(100*acima.length/Math.max(ok.length,1),0)+'% das calculadas; mediana '+fmt(d3.median(ok, e => e.mscore),2)+' (limiar '+fmt(lim,2)+')'],
    ['Accrual fora do padrão do setor', ok.filter(e => e.qualidade==='Baixa').length, 'a 0,10 ou mais da mediana do setor, para cima ou para baixo; mediana do mercado '+fmt(d3.median(ok, e => e.accrual),3)],
    ['Z-Score na zona de risco', ok.filter(e => e.zscore && e.zscore.zona==='Risco').length, 'de '+ok.filter(e => e.zscore).length+' com Z-Score (abaixo de 4,35); mediana '+fmt(d3.median(ok.filter(e => e.zscore), e => e.zscore.em),2)],
    ['Alerta crítico', ok.filter(e => e.alerta==='Crítico').length, 'M-Score acima do limiar e accrual fora do padrão do setor'],
    ['Com dado a conferir', ok.filter(e => !completo(e)).length, 'índice extremo, neutralizado ou exercício substituído'],
  ].map(x => '<div class="tile"><span>'+x[0]+'</span><b>'+x[1]+'</b><small>'+x[2]+'</small></div>').join('');
  document.getElementById('semDados').textContent = (E.length-ok.length)+' empresas ficaram sem M-Score por falta de demonstração nos dois períodos ou de contas essenciais.';
  [...new Set(ok.map(e => e.setor))].sort().forEach(s => { const o = document.createElement('option'); o.value = o.textContent = s; document.getElementById('fSetor').appendChild(o); });

  // ---------- histograma ----------
  let faixa = null;
  function desenharHist(){
    const svg = d3.select('#hist'), larg = document.getElementById('hist').parentNode.clientWidth - 12; svg.selectAll('*').remove();
    const W = Math.max(320, larg), H = 220, M = {t:16, r:12, b:30, l:36}; svg.attr('viewBox', `0 0 ${W} ${H}`);
    const lo = -5, hi = 2, passo = .25, bins = d3.range(lo, hi, passo).map(a => ({a, b:a+passo, n:0}));
    const base = document.getElementById('fCompleto').checked ? ok.filter(completo) : ok;
    base.forEach(e => { const v = Math.max(lo, Math.min(hi - 1e-9, e.mscore)); bins[Math.floor((v-lo)/passo)].n++; });
    const x = d3.scaleLinear().domain([lo, hi]).range([M.l, W-M.r]), y = d3.scaleLinear().domain([0, d3.max(bins, b => b.n)||1]).nice().range([H-M.b, M.t]);
    y.ticks(4).forEach(t => { svg.append('line').attr('x1',M.l).attr('x2',W-M.r).attr('y1',y(t)).attr('y2',y(t)).attr('stroke','var(--line)');
      svg.append('text').attr('x',M.l-6).attr('y',y(t)+3).attr('text-anchor','end').attr('font-size',10).attr('fill','var(--ink-3)').text(t); });
    d3.range(lo, hi+.01, 1).forEach(t => svg.append('text').attr('x',x(t)).attr('y',H-12).attr('text-anchor','middle').attr('font-size',10).attr('fill','var(--ink-3)').text((t===lo?'≤ ':t===hi?'≥ ':'')+fmt(t,0)));
    svg.selectAll('rect.b').data(bins).join('rect').attr('class','b').attr('x', b => x(b.a)+1).attr('width', b => Math.max(1, x(b.b)-x(b.a)-2)).attr('y', b => y(b.n)).attr('height', b => y(0)-y(b.n)).attr('rx',2)
      .attr('fill', b => b.a >= lim - 1e-9 || b.b > lim + 1e-9 ? 'var(--pos-2)' : 'var(--neu)').attr('opacity', b => faixa && faixa.a!==b.a ? .35 : 1).style('cursor','pointer')
      .on('mouseenter', (e,b) => mostrar(e, '<b>'+b.n+' empresas</b><br>M-Score de '+fmt(b.a,2)+' a '+fmt(b.b,2)+'<br><span class="fraco">clique para filtrar</span>')).on('mousemove', mover).on('mouseleave', esconder)
      .on('click', (e,b) => { faixa = faixa && faixa.a===b.a ? null : b; desenharHist(); filtrar(); });
    svg.append('line').attr('x1',x(lim)).attr('x2',x(lim)).attr('y1',M.t-6).attr('y2',H-M.b).attr('stroke','var(--ink)').attr('stroke-dasharray','4 3');
    svg.append('text').attr('x',x(lim)+5).attr('y',M.t+4).attr('font-size',10.5).attr('fill','var(--ink)').text('limiar −1,78');
    svg.append('text').attr('x',(M.l+W-M.r)/2).attr('y',H-1).attr('text-anchor','middle').attr('font-size',10).attr('fill','var(--ink-3)').text('M-Score');
  }
  desenharHist(); addEventListener('resize', () => { clearTimeout(window._rh); window._rh = setTimeout(desenharHist, 150); });

  // ---------- tabela ----------
  const corpo = document.querySelector('#tab tbody');
  const tk = e => /\d$/.test(e.ticker||'') ? e.ticker : '';
  const primeiroSinal = e => { const k = Object.keys(SINAL).find(k => (e.flags||[]).some(f => f.toLowerCase().startsWith(k))); return k ? k.toUpperCase()+': '+SINAL[k] : ''; };
  let ordem = {k:'mscore', asc:false};
  function linhas(){
    const q = semA(document.getElementById('fBusca').value).trim(), s = document.getElementById('fSetor').value, al = document.getElementById('fAlerta').value, zn = document.getElementById('fZona').value;
    const so = document.getElementById('fAcima').checked, comp = document.getElementById('fCompleto').checked, cev = document.getElementById('fEvento').checked;
    let r = ok.filter(e => (!q || semA(e.nome+' '+e.ticker+' '+e.cnpj).includes(q)) && (!s || e.setor===s) && (!al || e.alerta===al) && (!zn || (e.zscore && e.zscore.zona===zn)) && (!so || e.mscore > lim) && (!comp || completo(e)) && (!cev || e.nev > 0) && (!faixa || (e.mscore >= faixa.a && e.mscore < faixa.b) || (faixa.a===-5 && e.mscore < -5) || (faixa.b===2 && e.mscore >= 2)));
    const v = e => ordem.k==='alerta' ? ORDEM_ALERTA[e.alerta] : ordem.k==='flags' ? primeiroSinal(e) : ordem.k==='zscore' ? valor(e, 'zscore') : e[ordem.k];
    r.sort((a,b) => { const x = v(a), y = v(b); return (x==null) - (y==null) || (x>y?1:x<y?-1:0)*(ordem.asc?1:-1); });
    document.getElementById('fLimpar').hidden = !(q || s || al || zn || so || !comp || cev || faixa);
    document.getElementById('fInfo').textContent = r.length===ok.length ? r.length+' empresas' : r.length+' de '+ok.length+' empresas';
    document.getElementById('vazio').hidden = r.length > 0;
    return r;
  }
  function filtrar(){
    corpo.innerHTML = linhas().map(e => '<tr data-cnpj="'+e.cnpj+'" tabindex="0"><td class="t"><span class="nome" title="'+esc(e.nome)+'">'+esc(e.nome)+'</span> <span class="fraco">'+esc(tk(e))+'</span>'+(completo(e)?'':' <span class="av" title="dado incompleto">⚠</span>')+'</td><td class="t">'+esc(e.setor)+'</td>'
      +'<td>'+fmt(e.mscore,2)+'</td><td class="t"><span class="badge"><i style="background:'+COR_ALERTA[e.alerta]+'"></i>'+e.alerta+'</span></td><td>'+fmt(e.accrual,3)+'</td><td class="t">'+(e.qualidade||'–')+'</td><td>'+(e.zscore ? '<span class="badge"><i style="background:'+COR_ZONA[e.zscore.zona]+'"></i>'+fmt(e.zscore.em,2)+'</span>' : '<span class="fraco">–</span>')+'</td><td class="t fraco">'+esc(primeiroSinal(e))+'</td><td>'+(e.nev ? '<span title="eventos nos documentos dos últimos 12 meses">⚑ '+e.nev+'</span>' : '<span class="fraco">–</span>')+'</td></tr>').join('');
  }
  ['fBusca','fSetor','fAlerta','fZona','fAcima','fCompleto','fEvento'].forEach(id => document.getElementById(id).addEventListener(id==='fBusca'?'input':'change', filtrar));
  document.getElementById('fCompleto').addEventListener('change', desenharHist);
  document.getElementById('fLimpar').onclick = () => { ['fBusca','fSetor','fAlerta','fZona'].forEach(id => document.getElementById(id).value=''); document.getElementById('fAcima').checked = false; document.getElementById('fCompleto').checked = true; document.getElementById('fEvento').checked = false; faixa = null; desenharHist(); filtrar(); };
  document.querySelectorAll('#tab th[data-k]').forEach(th => th.addEventListener('click', () => { ordem = {k:th.dataset.k, asc: ordem.k===th.dataset.k ? !ordem.asc : th.classList.contains('t')}; filtrar(); }));
  corpo.addEventListener('click', e => { const tr = e.target.closest('tr[data-cnpj]'); if (tr) abrirFicha(tr.dataset.cnpj); });
  corpo.addEventListener('keydown', e => { const tr = e.target.closest('tr[data-cnpj]'); if (tr && e.key==='Enter') abrirFicha(tr.dataset.cnpj); });
  filtrar();

  // ---------- ficha ----------
  const gav = document.getElementById('gaveta'), porCnpj = new Map(E.map(e => [e.cnpj, e]));
  let empilhou = false;
  function abrirFicha(cnpj, daUrl){
    const e = porCnpj.get(cnpj); if (!e) return;
    const u = new URL(location.href); u.searchParams.set('empresa', cnpj);
    if (daUrl || document.body.classList.contains('aberta')) history.replaceState(history.state, '', u); else { history.pushState({ficha:1}, '', u); empilhou = true; }
    const cnpjF = cnpj.replace(/^(\d{2})(\d{3})(\d{3})(\d{4})(\d{2})$/,'$1.$2.$3/$4-$5');
    document.getElementById('gCab').innerHTML = '<div class="kicker">'+esc(e.setor)+' · CNPJ '+cnpjF+'</div><h2 id="gTitulo">'+esc(e.nome)+'</h2><span class="fraco pequeno">'+(tk(e)?esc(tk(e))+' · ':'')+perLongo(P(e))+'</span>';
    const pe = P(e), outroPer = pe.fim !== PER.fim ? '<p class="pequeno muted">Sem demonstração completa para os 12 meses até '+mesAno(PER.fim)+': esta empresa usa '+perLongo(pe)+'.</p>' : '';
    const av = e.avisos, alerta = av ? '<div class="avisos"><b>⚠ Dado a conferir.</b> '+[
        av.exercicio_substituido && av.exercicio_substituido.length ? 'O coletor não achou o exercício pedido e usou '+[...new Set(av.exercicio_substituido)].join(' e ')+'.' : '',
        av.contas_ausentes && Object.keys(av.contas_ausentes).length ? 'Contas não encontradas (calculadas como zero): '+Object.entries(av.contas_ausentes).map(([a, cs]) => a+': '+cs.map(c => (CAMPOS.find(x => x[0]===c)||[c,c])[1].toLowerCase()).join(', ')).join('; ')+'.' : '',
        av.indices_neutralizados && av.indices_neutralizados.length ? 'Índices que saíram negativos e foram trocados por 1: '+av.indices_neutralizados.join(', ')+'.' : '',
        av.indices_extremos && av.indices_extremos.length ? 'Índice fora da faixa usual ('+av.indices_extremos.map(k => k.toUpperCase()+' = '+fmt(e.indices[k], 2)).join(', ')+'): pode ser conta mapeada errado ou um ano atípico.' : ''
      ].filter(Boolean).join(' ')+' O M-Score desta empresa deve ser lido com cuidado.</div>' : '';
    const ix = Object.keys(NOMES), ref = D.referencias_alerta;
    document.getElementById('gCorpo').innerHTML = outroPer + alerta
      + '<div class="grade">'
      + '<div><small>M-Score '+infoBtn('mscore')+'</small><b>'+fmt(e.mscore,2)+'</b><em>'+(e.mscore > lim ? 'acima' : 'abaixo')+' do limiar de −1,78</em></div>'
      + '<div><small>Nível de alerta '+infoBtn('alerta')+'</small><b><span class="badge" style="font-size:1rem"><i style="background:'+COR_ALERTA[e.alerta]+';width:11px;height:11px"></i>'+e.alerta+'</span></b><em>'+(e.classificacao==='Potential Manipulator'?'possível manipuladora':'não manipuladora')+' pelo modelo</em></div>'
      + '<div><small>Accrual ratio '+infoBtn('accrual')+'</small><b>'+fmt(e.accrual,3)+'</b><em>qualidade dos lucros: '+(e.qualidade||'–').toLowerCase()+'</em></div>'
      + '<div><small>Z-Score de Altman '+infoBtn('zscore')+'</small><b>'+(e.zscore ? fmt(e.zscore.em,2) : '–')+'</b><em>'+(e.zscore ? ZONA_TXT[e.zscore.zona] : 'sem dado para calcular')+'</em></div>'
      + '<div><small>Risco normalizado</small><b>'+fmt(e.risco,1)+'</b><em>de 0 a 10 (M-Score de −5 a +2)</em></div></div>'
      + (() => { const t = e.fin && e.fin.t, t1 = e.fin && e.fin.t1; if (!t || t.net_income==null || t.cash_from_operations==null || !t.total_assets) return '';
          const acc = t.net_income - t.cash_from_operations, at = (t.total_assets + (t1.total_assets||0))/2, r = acc/at;
          const sa = e.accrual_setor, dv = sa ? sa.desvio : null, mdv = dv == null ? null : Math.abs(dv);
          const faixa = mdv == null ? '' : mdv < 0.05 ? 'abaixo de 0,05: qualidade alta' : mdv < 0.10 ? 'de 0,05 até 0,10: qualidade moderada' : 'a partir de 0,10: qualidade baixa';
          const grupoTxt = sa ? (sa.grupo ? esc(sa.grupo) : 'amostra toda')+', '+sa.n+' empresas' : '';
          return '<h3>Como chegamos na qualidade dos lucros '+infoBtn('qualidade')+'</h3><div class="tabela" style="max-height:none;border:1px solid var(--line);border-radius:8px"><table><tbody>'
            + '<tr><td class="t">Lucro líquido, '+perCurto(pe)+' (DRE 3.11)</td><td>'+fmt(mi(t.net_income),2)+'</td></tr>'
            + '<tr><td class="t">(−) Caixa das operações, '+perCurto(pe)+' (DFC 6.01)</td><td>'+fmt(mi(t.cash_from_operations),2)+'</td></tr>'
            + '<tr><td class="t"><b>(=) Accruals</b>: lucro que não passou pelo caixa</td><td><b>'+fmt(mi(acc),2)+'</b></td></tr>'
            + '<tr><td class="t">(÷) Ativo total médio ('+fmt(mi(t.total_assets),2)+' e '+fmt(mi(t1.total_assets),2)+')</td><td>'+fmt(mi(at),2)+'</td></tr>'
            + '<tr><td class="t"><b>(=) Accrual ratio</b></td><td><b>'+fmt(r,3)+'</b></td></tr>'
            + (sa ? '<tr><td class="t">(−) Mediana do setor '+infoBtn('setor')+' ('+grupoTxt+')</td><td>'+fmt(sa.mediana,3)+'</td></tr>'
              + '<tr><td class="t"><b>(=) Desvio da mediana</b>: a qualidade se lê pelo módulo</td><td><b>'+(dv > 0 ? '+' : '')+fmt(dv,3)+'</b></td></tr>' : '')
            + '</tbody></table></div>'
            + '<p class="pequeno fraco">'+(acc < 0 ? 'O caixa das operações superou o lucro. ' : '')
            + (sa ? 'Desvio em módulo '+faixa+'. '+(mdv < 0.05 ? 'O accrual está perto do normal do setor. ' : dv > 0 ? 'O lucro ficou acima do caixa mais do que é normal no setor: parte do resultado depende de lançamentos que ainda não viraram caixa. ' : 'O lucro ficou abaixo do caixa mais do que é normal no setor: pode ser baixa contábil, provisão grande ou despesa antecipada, que tendem a aliviar lucros futuros. ') : '')
            + 'R$ milhões quando a companhia publica em R$ mil, que é o caso geral.</p>'; })()
      + '<h3>Formação do M-Score '+infoBtn('contrib')+'</h3><svg id="contrib" role="img" aria-label="Contribuição de cada índice para o M-Score"></svg>'
      + '<h3>Os oito índices</h3><div class="tabela" style="max-height:none;border:1px solid var(--line);border-radius:8px"><table><thead><tr><th class="t">Índice</th><th>Valor</th><th>Referência de alerta</th><th>No setor '+infoBtn('setor')+'</th><th>Contribuição</th></tr></thead><tbody>'
      + ix.map(k => { const v = e.indices[k], sinal = v!=null && v > ref[k]; return '<tr><td class="t"><b>'+k.toUpperCase()+'</b> '+infoBtn(k)+'<br><span class="fraco">'+NOMES[k]+'</span></td><td>'+fmt(v, k==='tata'?4:3)+(sinal?' <span class="av" title="acima da referência">▲</span>':'')+'</td><td>'+fmt(ref[k], k==='tata'?3:3)+'</td><td>'+pTxt(posicao(e, k))+'</td><td>'+(e.contrib[k]>0?'+':'')+fmt(e.contrib[k],3)+'</td></tr>'; }).join('')
      + '</tbody></table></div>'
      + ((e.flags||[]).length ? '<h3>Sinais mais fortes</h3><ul class="pequeno" style="padding-left:1.1rem;margin:.2rem 0">'+ix.filter(k => (e.flags||[]).some(f => f.toLowerCase().startsWith(k))).map(k => '<li><b>'+k.toUpperCase()+'</b> em '+fmt(e.indices[k], k==='tata'?4:2)+': '+SINAL[k]+'</li>').join('')+'</ul>' : '<p class="pequeno muted">Nenhum índice acima da referência de alerta.</p>')
      + (() => { const z = e.zscore, Z = D.zscore;
          if (!z || !Z) return '<h3>Z-Score de Altman '+infoBtn('zscore')+'</h3><p class="pequeno muted">Sem Z-Score: falta EBIT, patrimônio líquido ou lucros retidos nas demonstrações deste período, ou o passivo total não é positivo.</p>';
          const q = posicao(e, 'zscore');
          return '<h3>Z-Score de Altman '+infoBtn('zscore')+'</h3><div class="tabela" style="max-height:none;border:1px solid var(--line);border-radius:8px"><table><thead><tr><th class="t">Índice</th><th>Valor</th><th>Peso</th><th>No setor '+infoBtn('setor')+'</th><th>Contribuição</th></tr></thead><tbody>'
            + Object.keys(NOMES_Z).map(k => '<tr><td class="t"><b>'+k.toUpperCase()+'</b> '+infoBtn(k)+'<br><span class="fraco">'+NOMES_Z[k]+'</span></td><td>'+fmt(z.x[k],3)+'</td><td>'+fmt(Z.coeficientes[k],2)+'</td><td>'+pTxt(posicao(e, k))+'</td><td>'+(z.contrib[k]>0?'+':'')+fmt(z.contrib[k],3)+'</td></tr>').join('')
            + '<tr><td class="t">(+) Constante de mercados emergentes</td><td></td><td></td><td></td><td>+'+fmt(Z.constante,2)+'</td></tr>'
            + '<tr><td class="t"><b>(=) EM score</b> '+infoBtn('zona')+'</td><td></td><td></td><td>'+pTxt(q)+'</td><td><b>'+fmt(z.em,2)+'</b></td></tr></tbody></table></div>'
            + '<p class="pequeno"><span class="badge"><i style="background:'+COR_ZONA[z.zona]+'"></i>'+ZONA_TXT[z.zona]+'</span>: '
            + (z.zona==='Segura' ? 'acima de '+fmt(Z.segura,2)+'.' : z.zona==='Cinzenta' ? 'entre '+fmt(Z.risco,2)+' e '+fmt(Z.segura,2)+'.' : 'abaixo de '+fmt(Z.risco,2)+'.')
            + ' Mede risco de insolvência, não manipulação, e não entra no nível de alerta.</p>'; })()
      + (() => { const ev = EVE[e.cnpj] || []; if (!EV || !EV.classificados) return '';
          return '<h3>Eventos nos documentos (JEV) '+infoBtn('jev')+'</h3>' + (ev.length ? '<ul class="pequeno" style="padding-left:1.1rem;margin:.2rem 0">'+ev.map(x => '<li><span class="fraco">'+x.data.split('-').reverse().join('/')+'</span> <b>'+NOME_EV[x.evento]+'</b>: <a href="'+esc(x.url)+'" target="_blank" rel="noopener">'+esc(x.titulo)+'</a> <span class="fraco">('+x.categoria.toLowerCase()+', confiança '+fmt(x.confianca,2)+(x.base==='titulo'?', classificado pelo título':'')+')</span></li>').join('')+'</ul>' : '<p class="pequeno muted">Nenhum evento desse tipo nos fatos relevantes e comunicados dos últimos 12 meses.</p>')
            + '<p class="pequeno fraco">Classificação automática pelo JEV; leia o documento original. Não altera o M-Score.</p>'; })()
      + '<h3>Números de base</h3><p class="pequeno fraco" style="margin-top:0">'+(e.individual ? 'Demonstrações individuais'+(pe.ltm ? '' : ' da DFP')+(e.individual.length===1 ? ' em '+e.individual[0] : '')+': a companhia não publica consolidado com valores (em geral, por não ter controladas). ' : pe.ltm ? 'Demonstrações consolidadas. ' : 'Demonstrações consolidadas da DFP. ')+(pe.ltm ? 'Resultado e caixa somam os últimos 12 meses (ITR do trimestre mais DFP do exercício anterior); as contas de balanço são as do fim do trimestre. ' : '')+'R$ milhões quando a companhia publica em R$ mil, que é o caso geral.</p>'
      + '<div class="tabela" style="max-height:none;border:1px solid var(--line);border-radius:8px"><table><thead><tr><th class="t">Conta</th><th>'+perCurto(pe)+'</th><th>'+perCurto(pe, true)+'</th><th>Variação</th></tr></thead><tbody>'
      + CAMPOS.map(([k, n]) => { const a = e.fin.t[k], b = e.fin.t1[k], vr = b ? (a/b-1)*100 : null; return '<tr><td class="t">'+n+'</td><td>'+fmt(mi(a),2)+'</td><td>'+fmt(mi(b),2)+'</td><td>'+(vr==null||!isFinite(vr)?'–':(vr>0?'+':'')+fmt(vr,1)+'%')+'</td></tr>'; }).join('')
      + '</tbody></table></div>';
    desenharContrib(e);
    gav.hidden = false; requestAnimationFrame(() => document.body.classList.add('aberta')); document.getElementById('gFechar').focus({preventScroll:true});
  }
  function desenharContrib(e){
    const svg = d3.select('#contrib'), W = 500, lin = 24, M = {t:6, r:64, b:6, l:58};
    const itens = [{k:'constante', v:D.coeficientes.intercept}, ...Object.keys(NOMES).map(k => ({k, v:e.contrib[k]}))];
    const H = M.t + (itens.length+1)*lin + M.b; svg.attr('viewBox', `0 0 ${W} ${H}`);
    let acc = 0; itens.forEach(it => { it.a = acc; acc += it.v; it.b = acc; });
    const vals = itens.flatMap(it => [it.a, it.b]).concat([lim]), x = d3.scaleLinear().domain([Math.min(0, d3.min(vals)), Math.max(0, d3.max(vals))]).nice().range([M.l, W-M.r]);
    svg.append('line').attr('x1',x(lim)).attr('x2',x(lim)).attr('y1',M.t).attr('y2',H-M.b).attr('stroke','var(--ink)').attr('stroke-dasharray','4 3');
    svg.append('line').attr('x1',x(0)).attr('x2',x(0)).attr('y1',M.t).attr('y2',H-M.b).attr('stroke','var(--line-2)');
    itens.forEach((it, i) => { const y = M.t + i*lin;
      svg.append('text').attr('x',0).attr('y',y+lin/2+4).attr('font-size',11).attr('fill','var(--ink-2)').text(it.k==='constante'?'constante':it.k.toUpperCase());
      svg.append('rect').attr('x',x(Math.min(it.a,it.b))).attr('y',y+5).attr('width',Math.max(1.5,Math.abs(x(it.b)-x(it.a)))).attr('height',lin-10).attr('rx',2).attr('fill', it.k==='constante' ? 'var(--neu)' : it.v > 0 ? 'var(--pos-2)' : 'var(--neg-2)');
      svg.append('text').attr('x',W-M.r+6).attr('y',y+lin/2+4).attr('font-size',11).attr('fill','var(--ink)').style('font-variant-numeric','tabular-nums').text((it.v>0?'+':'')+fmt(it.v,2)); });
    const yf = M.t + itens.length*lin;
    svg.append('text').attr('x',0).attr('y',yf+lin/2+4).attr('font-size',11).attr('font-weight',700).attr('fill','var(--ink)').text('M-Score');
    svg.append('circle').attr('cx',x(acc)).attr('cy',yf+lin/2).attr('r',6).attr('fill', acc > lim ? 'var(--pos-2)' : 'var(--neg-2)').attr('stroke','var(--surface)').attr('stroke-width',2);
    svg.append('text').attr('x',W-M.r+6).attr('y',yf+lin/2+4).attr('font-size',11).attr('font-weight',700).attr('fill','var(--ink)').text(fmt(acc,2));
    svg.append('text').attr('x',x(lim)+4).attr('y',H-M.b-2).attr('font-size',9.5).attr('fill','var(--ink-3)').text('limiar');
  }
  function fecharFicha(viaHistorico){
    if (!document.body.classList.contains('aberta')) return;
    if (!viaHistorico && empilhou && history.state && history.state.ficha) { empilhou = false; history.back(); return; }
    document.body.classList.remove('aberta'); setTimeout(() => { if (!document.body.classList.contains('aberta')) gav.hidden = true; }, 280);
    const u = new URL(location.href); if (u.searchParams.has('empresa')) { u.searchParams.delete('empresa'); history.replaceState(null, '', u); }
  }
  document.getElementById('gFechar').onclick = () => fecharFicha(); document.getElementById('fundo').onclick = () => fecharFicha();
  document.addEventListener('keydown', ev => { if (ev.key==='Escape') fecharFicha(); });
  addEventListener('popstate', () => { const c = new URLSearchParams(location.search).get('empresa'); c ? abrirFicha(c, true) : fecharFicha(true); });
  const inicial = new URLSearchParams(location.search).get('empresa'); if (inicial) abrirFicha(inicial, true);
}
"""


HTML_BANCOS = """<!doctype html>
<html lang="pt-BR" data-estilo="terminal">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bancos · Qualidade dos Lucros</title>
<meta name="description" content="Projeto educacional: triagem da qualidade dos lucros das instituições financeiras com os dados do IF.data do Banco Central.">
__ALT__
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Inter:wght@400;500;600;700&family=Newsreader:opsz,wght@6..72,500;6..72,600&display=swap" rel="stylesheet">
<style>__CSS__</style>
<script>try{document.documentElement.dataset.theme=localStorage.getItem('tema')||'dark'}catch(e){document.documentElement.dataset.theme='dark'}</script>
</head>
<body>
<header class="site-topo"><div class="site-in"><a class="site-marca" href="/">Alisson Prata</a><nav class="site-menu" aria-label="Seções"><a href="/artigos">Artigos</a><a href="/grafo-credito">Grafo de Crédito</a><a href="/qualidade/" aria-current="page">Qualidade dos Lucros</a><a href="/calculadora">Calculadora</a><a href="/regimes">Regimes</a><a href="https://mercado.alissonprata.io/">Mercado</a></nav><div class="site-acoes"><button id="tema" class="site-tema" type="button" aria-label="Alternar tema claro ou escuro" title="Tema claro ou escuro">◐</button><script>document.getElementById('tema').addEventListener('click',()=>{const r=document.documentElement;r.dataset.theme=r.dataset.theme==='dark'?'light':'dark';try{localStorage.setItem('tema',r.dataset.theme)}catch(e){}})</script><!--idioma--></div></div></header>
<main>
<div class="kicker">Qualidade dos lucros · instituições financeiras</div>
<h1>Bancos e instituições financeiras: sinais CAMELS</h1>
<p class="dek">O M-Score de Beneish não serve para bancos: não há estoque nem margem bruta, e o lançamento que mais mexe no lucro de um banco é a provisão para perdas de crédito. Esta aba faz a triagem equivalente para todas as instituições do IF.data do Banco Central, com oito sinais que comparam o período com o mesmo período do ano anterior. <span id="dekAnos"></span></p>
<div class="educ" role="note"><b>Projeto educacional e pessoal, sem fim comercial.</b> É uma triagem: um sinal aceso aponta onde olhar, não indica fraude nem risco de quebra. Os dados são os que as instituições informam ao Banco Central e podem conter erros. Nada aqui é recomendação de investimento.</div>

<div class="linha-abas"><nav class="abas" aria-label="Universo"><a href="/qualidade/">Empresas · Qualidade Contábil</a><a href="/qualidade/bancos/" aria-current="page">Bancos · CAMELS</a></nav><p class="pequeno fraco data-topo"><span id="topoData">carregando…</span> · <a href="#metodo">Método e limites</a></p></div>
<div class="tiles" id="tiles"></div>

<section id="instituicoes">
<h2>Instituições</h2>
<p class="muted pequeno">Clique numa linha para ver os oito índices, o retrato de capital, crédito e rentabilidade nos dois períodos e os números de base. Conglomerados aparecem pelo consolidado prudencial; as demais, individualmente. Por padrão a tabela mostra só as instituições com carteira de crédito nos dois períodos (as avaliadas).</p>
<div class="painel">
<div class="filtros">
<input id="fBusca" type="search" placeholder="Buscar instituição" aria-label="Buscar instituição">
<select id="fTipo" aria-label="Tipo de instituição"><option value="">Todos os tipos</option></select>
<select id="fSeg" aria-label="Segmento"><option value="">Todos os segmentos</option><option>S1</option><option>S2</option><option>S3</option><option>S4</option><option>S5</option></select>
<select id="fAlerta" aria-label="Nível de alerta"><option value="">Todos os alertas</option><option>Crítico</option><option>Lucro a conferir</option><option>Atenção</option><option>Normal</option></select>
<label class="chk"><input type="checkbox" id="fAval" checked> só avaliadas</label>
<span class="espaco"></span><span id="fInfo" class="pequeno fraco" aria-live="polite"></span><button id="fLimpar" hidden>Limpar filtros</button>
</div>
<div class="tabela"><table id="tab"><thead><tr>
<th class="t" data-k="nome">Instituição</th><th class="t" data-k="segmento">Seg. <button type="button" class="info" data-info="segmento">i</button></th>
<th data-k="ativo">Ativo (R$ bi)</th><th class="t" data-k="alerta">Alerta <button type="button" class="info" data-info="alerta">i</button></th>
<th data-k="nsin">Sinais</th><th data-k="basileia">Basileia <button type="button" class="info" data-info="basileia">i</button></th>
<th data-k="problematicos">Problemáticos <button type="button" class="info" data-info="problematicos">i</button></th>
<th data-k="cobertura">Cobertura <button type="button" class="info" data-info="cobertura">i</button></th>
<th data-k="roe">ROE <button type="button" class="info" data-info="roe">i</button></th></tr></thead><tbody></tbody></table>
<p id="vazio" class="vazio" hidden>Nenhuma instituição com esses filtros.</p></div>
</div>
<p class="pequeno fraco" id="semDados"></p>
</section>

<section id="metodo">
<h2>Método e limites</h2>
<ul class="metodo pequeno">
<li><b>Dados.</b> IF.data do Banco Central: balanço, demonstração de resultado, carteira de crédito e capital dos Conglomerados Prudenciais e Instituições Independentes, na última data-base publicada e na mesma data-base do ano anterior. Desde janeiro de 2025 as instituições seguem a Resolução CMN 4.966 (perda esperada, no lugar da antiga provisão por nível de risco), então a comparação usa só datas-base sob a regra nova. Em junho e dezembro a demonstração de resultado acumula o semestre; em março e setembro, o trimestre. Taxas de fluxo (ROE, custo do risco) aparecem anualizadas.</li>
<li><b>Por que não o M-Score.</b> Os oito índices de Beneish usam receita de vendas, margem bruta, recebíveis, imobilizado e depreciação, que não descrevem um banco. O próprio M-Score foi estimado sem instituições financeiras.</li>
<li><b>De onde vêm os sinais.</b> A leitura de instituições financeiras do currículo do CFA (Level II, análise de demonstrações financeiras) organiza a análise pelo CAMELS (capital, qualidade dos ativos, gestão, resultados, liquidez e sensibilidade a mercado) e aponta como riscos à qualidade dos lucros de um banco a estimativa de perda de crédito, os ganhos de valor justo e outros resultados não recorrentes e o crescimento acelerado da carteira. Os sinais traduzem isso em índices de um período contra o anterior, no formato dos índices de Beneish.</li>
<li><b>Dois eixos.</b> Os sinais medem coisas diferentes e não são somados. <b>Lucro</b> (IPR, ICO, VRN, ICC): o resultado pode estar maior do que deveria. <b>Solidez</b> (IAP, ICA, BPM, BAS): piora transparente do crédito ou do capital, que não infla o lucro. Cobertura caindo junto com ativos problemáticos subindo conta como um evento só, de solidez, porque uma puxa a outra quase por construção. É a mesma lógica do site das empresas, que combina o M-Score com a qualidade dos lucros.</li>
<li><b>Nível de alerta.</b> Crítico: sinal nos dois eixos, o lucro possivelmente inflado enquanto o risco sobe, ou capital abaixo do mínimo (Basileia abaixo de 10,5% ou patrimônio negativo). Lucro a conferir: dois ou mais sinais de lucro; na validação histórica eles antecipam queda do lucro, não estresse de capital, por isso o nome. Atenção: sinais num eixo só. Normal: nenhum. Não há coeficientes: Beneish estimou os dele com uma amostra de empresas que manipularam resultados, e não existe amostra equivalente de bancos brasileiros. As réguas de cada sinal são escolhas do projeto, não valores da literatura.</li>
<li><b>Pares e porte.</b> A ficha mostra, ao lado de cada índice, a mediana das instituições avaliadas do mesmo tipo: um índice alto num ano em que o tipo todo piorou pesa menos. Carteira de crédito abaixo de R$ 10 milhões fica sem avaliação, porque poucos contratos mexem demais nos índices.</li>
<li><b>O que a triagem não mede.</b> Mudança de estratégia, aquisições, venda de carteira, operações estruturadas, cooperativas que repassam recursos à central e o contexto de cada instituição. Instituições sem carteira de crédito (corretoras, distribuidoras, muitas instituições de pagamento) aparecem com o retrato, sem avaliação.</li>
<li><b>Referências.</b> CFA Institute, Level II, Financial Statement Analysis: Analysis of Financial Institutions. Beaver e Engel (1996) e Ahmed, Takeda e Thomas (1999) sobre provisão para perdas de crédito como instrumento de gerenciamento de resultados.</li>
</ul>
<h3>Validação histórica</h3>
<div id="validacao" class="pequeno muted"><p>Carregando…</p></div>
<h3>Glossário</h3>
<dl id="glossario" class="glossario"></dl>
</section>

<footer><p id="rodape"></p>Fonte: Banco Central do Brasil, IF.data. Projeto educacional de <a href="https://www.alissonprata.io/">Alisson Prata</a>; código em <a href="https://github.com/alissondpoliveira/Evaluating-Quality-of-Financial-Reports">GitHub</a>. Não constitui recomendação de investimento.</footer>
</main>
<footer class="site-rodape"><div class="site-in"><a class="site-marca" href="/">Alisson Prata</a><p class="links"><a href="https://www.linkedin.com/in/alissonpoliveira">LinkedIn</a><a href="https://github.com/alissondpoliveira">GitHub</a><a href="https://alissonoliveiracfp.substack.com/">Assinar no Substack</a><a href="https://www.linkedin.com/newsletters/financial-syntax-7449592226130874368/">Assinar no LinkedIn</a></p><p class="aviso">Conteúdo de estudo e opinião pessoal, sem vínculo institucional. Nada aqui é recomendação de investimento.</p></div></footer>
<div id="fundo" class="fundo"></div>
<aside id="gaveta" class="gaveta" role="dialog" aria-labelledby="gTitulo" hidden>
<div class="gav-topo"><div id="gCab" style="flex:1;min-width:0"></div><button id="gFechar" class="icone" aria-label="Fechar a ficha">✕</button></div>
<div id="gCorpo" class="gav-corpo"></div>
</aside>
<script>__JS__</script>
</body>
</html>
"""

JS_BANCOS = r"""
const fmt = (v, c=2) => v==null||isNaN(v) ? '–' : Number(v).toLocaleString('pt-BR',{minimumFractionDigits:c,maximumFractionDigits:c}).replace('-', '−');
const pct = (v, c=1) => v==null||isNaN(v) ? '–' : fmt(100*v, c)+'%';
const EN = document.documentElement.lang === 'en';
const MES = EN ? ['','Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'] : ['','jan','fev','mar','abr','mai','jun','jul','ago','set','out','nov','dez'];
const mesAno = s => MES[+s.slice(5,7)]+'/'+s.slice(0,4);
const perLongo = p => p.ltm ? '12 meses até '+mesAno(p.fim)+' contra 12 meses até '+mesAno(p.fim_ant) : 'exercício '+p.fim.slice(0,4)+' contra '+p.fim_ant.slice(0,4);
const perCurto = (p, ant) => { const s = ant ? p.fim_ant : p.fim; return p.ltm ? '12m até '+mesAno(s) : s.slice(0,4); };
const maiusc = t => t.charAt(0).toUpperCase()+t.slice(1);
const esc = t => String(t ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/"/g,'&quot;');
const semA = t => String(t||'').normalize('NFD').replace(/[̀-ͯ]/g,'').toLowerCase();
const COR_ALERTA = {'Crítico':'var(--pos-2)','Lucro a conferir':'var(--pos-1)','Atenção':'var(--aviso)','Normal':'var(--neu)'};
const ORDEM_ALERTA = {'Crítico':3,'Lucro a conferir':2,'Atenção':1,'Normal':0};
const SINAIS = ['ipr','ico','vrn','icc','iap','ica','bpm','bas'];
const EIXO = {ipr:'lucro', ico:'lucro', vrn:'lucro', icc:'lucro', iap:'solidez', ica:'solidez', bpm:'solidez', bas:'solidez'};
const EIXO_NOME = {lucro:'Lucro', solidez:'Solidez'};
const NOMES = {ipr:'Provisão', ico:'Cobertura', iap:'Ativos problemáticos', icc:'Crescimento da carteira', vrn:'Resultado não recorrente', ica:'Capital', bpm:'Basileia perto do mínimo', bas:'Capital abaixo do mínimo'};
const SINAL = {ipr:'provisão caiu sem queda do risco', ico:'cobertura dos problemáticos caiu', iap:'ativos problemáticos subiram', icc:'carteira cresceu rápido', vrn:'lucro mais dependente de resultado não recorrente', ica:'capital caindo perto do mínimo', bpm:'Basileia entre 10,5% e 13%', bas:'Basileia abaixo de 10,5% ou patrimônio negativo'};
const GLOSS = {
  alerta:{t:'Nível de alerta', d:'Combina os dois eixos de sinais. Lucro: IPR, ICO, VRN e ICC (o resultado pode estar maior do que deveria). Solidez: IAP, ICA, BPM e BAS (piora do crédito ou do capital).', l:'Crítico: sinal nos dois eixos, ou capital abaixo do mínimo. Lucro a conferir: dois ou mais sinais de lucro. Atenção: sinais num eixo só. Normal: nenhum. ICO aceso junto com IAP conta como solidez. É triagem: aponta onde olhar, não conclui.'},
  pares:{t:'Mediana dos pares', d:'Mediana do índice entre as instituições avaliadas do mesmo tipo (bancos múltiplos, cooperativas, financeiras etc.) na mesma data-base.', l:'Se o índice da instituição está perto da mediana, a mudança veio do ciclo do setor, não dela. A régua do sinal não muda com os pares; a coluna serve para ler o contexto.'},
  segmento:{t:'Segmento (Resolução 4.553)', d:'Classificação prudencial do Banco Central pelo porte e pela atividade internacional.', l:'S1: bancos com ativo acima de 10% do PIB ou atividade internacional relevante. S2 a S4: porte decrescente. S5: instituições pequenas com regulação simplificada (muitas cooperativas).'},
  basileia:{t:'Índice de Basileia', d:'Patrimônio de referência dividido pelos ativos ponderados pelo risco (RWA).', fx:'Basileia = PR / RWA', l:'O mínimo regulatório é 8%, mais 2,5% de adicional de conservação: abaixo de 10,5% a instituição tem restrições. Quanto maior, mais colchão para absorver perdas.'},
  problematicos:{t:'Ativos problemáticos', d:'Operações em atraso relevante ou com indício de que não serão pagas (estágio 3 da Resolução 4.966), sobre a carteira de crédito.', l:'Mede a qualidade da carteira. Sobe primeiro no ciclo de crédito, antes da inadimplência formal.'},
  cobertura:{t:'Cobertura', d:'Estoque de perda esperada (a provisão acumulada no balanço) dividido pelos ativos problemáticos.', fx:'Cobertura = estoque de perda esperada / ativos problemáticos', l:'Acima de 1, a provisão acumulada cobre os problemáticos. Cobertura caindo com problemáticos subindo é o sinal clássico de provisão insuficiente.'},
  roe:{t:'ROE anualizado', d:'Lucro líquido do período, anualizado, sobre o patrimônio líquido.', l:'Rentabilidade alta não é sinal de problema por si; a pergunta da triagem é se ela vem de provisão menor ou de resultado não recorrente.'},
  custo:{t:'Custo do risco', d:'Despesa de perda esperada de crédito do período, anualizada, sobre a carteira.', l:'Quanto do crédito a instituição espera perder por ano. Varia muito com o tipo de carteira: cartão e crédito pessoal têm custo bem maior que crédito imobiliário.'},
  ipr:{t:'IPR: índice de provisão', d:'Taxa de provisão (despesa de perda esperada sobre a carteira) do ano anterior dividida pela deste ano.', fx:'IPR = (Prov/Carteira)_{t−1} ÷ (Prov/Carteira)_t', l:'Acima de 1,25 com ativos problemáticos sem melhora acende o sinal: a provisão caiu sem que o risco caísse, e o lucro ficou maior por causa da estimativa. Reversão de provisão nessas condições também acende. É o análogo bancário do accrual.'},
  ico:{t:'ICO: índice de cobertura', d:'Cobertura do ano anterior dividida pela deste ano.', fx:'ICO = Cobertura_{t−1} ÷ Cobertura_t', l:'Acima de 1,25 acende: o estoque de provisão passou a cobrir bem menos os ativos problemáticos.'},
  iap:{t:'IAP: índice de ativos problemáticos', d:'Peso dos ativos problemáticos na carteira neste ano contra o anterior.', fx:'IAP = (Probl/Carteira)_t ÷ (Probl/Carteira)_{t−1}', l:'Acima de 1,30, com problemáticos de pelo menos 3% da carteira, acende. A régua é alta porque o sistema todo piorou no período (mediana de 1,17).'},
  icc:{t:'ICC: índice de crescimento da carteira', d:'Carteira de crédito deste ano dividida pela do ano anterior.', fx:'ICC = Carteira_t ÷ Carteira_{t−1}', l:'Acima de 1,30 acende. Crescimento não é problema, mas carteira nova ainda não atrasou: dilui os problemáticos e antecipa receita de juros antes das perdas. É o análogo do SGI de Beneish.'},
  vrn:{t:'VRN: variação do resultado não recorrente', d:'Diferença entre o peso do resultado não recorrente na receita deste ano e o do ano anterior. Não recorrente: câmbio, valor justo e outros resultados de títulos, derivativos, participações e outras receitas e despesas.', fx:'VRN = (NR/Receita)_t − (NR/Receita)_{t−1}', l:'Acende acima de 0,15 se ao menos metade da virada do não recorrente chegou ao resultado antes do IR (repasse ≥ 50%). Se o resultado antes do IR andou bem menos que o não recorrente, a virada foi compensada em outra linha, como hedge de moeda ou captação em moeda estrangeira, e não inflou o lucro.'},
  ica:{t:'ICA: índice de capital', d:'Basileia do ano anterior dividida pela deste ano.', fx:'ICA = Basileia_{t−1} ÷ Basileia_t', l:'Acima de 1,15, com Basileia abaixo de 15%, acende: capital caindo perto do mínimo aumenta a pressão para mostrar resultado. É o análogo do LVGI.'},
  bpm:{t:'BPM: Basileia perto do mínimo', d:'Índice de Basileia entre 10,5% e 13%.', l:'Sinal de nível. Na validação histórica (2015 a 2024), foi o previsor mais forte: 13% dessas instituições ficaram abaixo do mínimo ou com patrimônio negativo em até 24 meses, contra menos de 1% das que tinham Basileia de 15% ou mais.'},
  bas:{t:'BAS: capital abaixo do mínimo', d:'Índice de Basileia abaixo do mínimo de 8% mais o adicional de conservação de 2,5%, ou patrimônio líquido não positivo.', l:'Sinal de nível, não de variação: a instituição está abaixo do que a regulação exige sem restrições. Sozinho já leva a Crítico.'},
};
const infoBtn = k => '<button type="button" class="info" data-info="'+k+'" aria-label="O que é: '+GLOSS[k].t+'">i</button>';
const corpoG = g => '<p>'+g.d+'</p>'+(g.fx?'<span class="formula">'+esc(g.fx)+'</span>':'')+(g.l?'<p><span class="fraco">Como ler:</span> '+g.l+'</p>':'');
document.getElementById('glossario').innerHTML = Object.values(GLOSS).map(g => '<div><dt>'+g.t+'</dt><dd>'+g.d+(g.fx?'<span class="formula">'+esc(g.fx)+'</span>':'')+(g.l?'<span class="fraco">Como ler: '+g.l+'</span>':'')+'</dd></div>').join('');
(function(){
  const pop = document.createElement('div'); pop.className = 'info-pop'; pop.setAttribute('role','tooltip'); document.body.appendChild(pop);
  let fixo = null;
  function abrir(b){ const g = GLOSS[b.dataset.info]; if (!g) return; pop.innerHTML = '<b>'+g.t+'</b>'+corpoG(g);
    pop.style.display = 'block'; const r = b.getBoundingClientRect(), w = Math.min(360, innerWidth-16); pop.style.width = w+'px';
    pop.style.left = Math.max(8, Math.min(r.left + r.width/2 - w/2, innerWidth - w - 8))+'px';
    const h = pop.offsetHeight; pop.style.top = (r.bottom+8+h <= innerHeight-8 ? r.bottom+8 : Math.max(8, r.top-8-h))+'px'; }
  const fechar = () => { pop.style.display = 'none'; fixo = null; };
  document.addEventListener('mouseover', e => { const b = e.target.closest('.info'); if (b && !fixo) abrir(b); });
  document.addEventListener('mouseout', e => { const b = e.target.closest('.info'); if (b && !fixo && !b.contains(e.relatedTarget)) fechar(); });
  document.addEventListener('click', e => { const b = e.target.closest('.info'); if (b) { e.preventDefault(); e.stopPropagation(); if (fixo===b) fechar(); else { abrir(b); fixo = b; } return; } if (fixo && !e.target.closest('.info-pop')) fechar(); }, true);
  document.addEventListener('keydown', e => { if (e.key==='Escape' && pop.style.display==='block') { fechar(); e.stopPropagation(); } }, true);
})();

// versão em inglês (site/public/en): meses e datas no formato de lá; TD troca valores dos dados (window.TRD, ver i18n.py)
const TD = v => (window.TRD && window.TRD[v]) || v;
const MESES = EN ? ['','Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'] : ['','jan','fev','mar','abr','mai','jun','jul','ago','set','out','nov','dez'];
const dataBR = s => { const m = /^(\d{2})\/(\d{2})\/(\d{4})$/.exec(s || ''); return EN && m ? MESES[+m[2]]+' '+(+m[1])+', '+m[3] : s; };
fetch('/qualidade/bancos.json', {cache:'no-cache'}).then(r => r.json()).then(iniciar).catch(() => { document.getElementById('topoData').textContent = 'falha ao carregar os dados; recarregue a página'; });

function iniciar(D){
  const db = x => MESES[x % 100]+'/'+Math.floor(x/100), per = D.meses===6 ? '1º semestre' : 'trimestre';
  const T = db(D.data_base), T1 = db(D.anterior);
  const I = D.instituicoes, ok = I.filter(x => x.avaliavel);
  I.forEach(x => { const i = x.ind || {}; x.nsin = (x.sinais||[]).length; x.basileia = i.basileia; x.problematicos = i.problematicos; x.cobertura = i.cobertura; x.roe = i.roe; });
  document.getElementById('topoData').textContent = 'bancos · '+T+' contra '+T1+' · atualizado '+D.gerado_em;
  document.getElementById('dekAnos').textContent = 'Data-base de '+T+' contra '+T1+'.';
  document.getElementById('rodape').textContent = 'Data-base de '+T+' contra '+T1+'. Dados gerados em '+D.gerado_em+' (horário de Brasília).';
  const conta = a => ok.filter(x => x.alerta===a).length;
  document.getElementById('tiles').innerHTML = [
    ['Instituições avaliadas', ok.length, 'de '+I.length+' no IF.data'],
    ['Alerta crítico', conta('Crítico'), 'lucro e solidez, ou capital abaixo do mínimo'],
    ['Lucro a conferir', conta('Lucro a conferir'), 'dois ou mais sinais de lucro'],
    ['Sinal mais comum', (() => { const c = {}; ok.forEach(x => x.sinais.forEach(s => c[s] = (c[s]||0)+1)); const k = Object.keys(c).sort((a,b) => c[b]-c[a])[0]; return k ? k.toUpperCase() : '–'; })(), 'entre as avaliadas'],
    ['Basileia mediana', pct(d3m(ok.map(x => x.basileia))), 'mínimo regulatório: 10,5%'],
  ].map(x => '<div class="tile"><span>'+x[0]+'</span><b>'+x[1]+'</b><small>'+x[2]+'</small></div>').join('');
  document.getElementById('semDados').textContent = (I.length-ok.length)+' instituições sem avaliação: sem carteira de crédito nos dois períodos, carteira abaixo de R$ 10 milhões ou sem dado na data-base anterior.';
  [...new Set(I.map(x => x.tipo))].sort().forEach(s => { const o = document.createElement('option'); o.value = o.textContent = s; document.getElementById('fTipo').appendChild(o); });

  const corpo = document.querySelector('#tab tbody');
  let ordem = {k:'ativo', asc:false};
  function linhas(){
    const q = semA(document.getElementById('fBusca').value).trim(), tp = document.getElementById('fTipo').value, sg = document.getElementById('fSeg').value, al = document.getElementById('fAlerta').value, av = document.getElementById('fAval').checked;
    let r = I.filter(x => (!q || semA(x.nome).includes(q)) && (!tp || x.tipo===tp) && (!sg || x.segmento===sg) && (!al || x.alerta===al) && (!av || x.avaliavel));
    const v = x => ordem.k==='alerta' ? (x.avaliavel ? ORDEM_ALERTA[x.alerta] : null) : x[ordem.k];
    r.sort((a,b) => { const x = v(a), y = v(b); return (x==null) - (y==null) || (x>y?1:x<y?-1:0)*(ordem.asc?1:-1); });
    document.getElementById('fLimpar').hidden = !(q || tp || sg || al || !av);
    document.getElementById('fInfo').textContent = r.length+' instituições';
    document.getElementById('vazio').hidden = r.length > 0;
    return r;
  }
  function filtrar(){
    corpo.innerHTML = linhas().slice(0, 600).map(x => '<tr data-cod="'+x.codigo+'" tabindex="0"><td class="t"><span class="nome" title="'+esc(x.nome)+'">'+esc(x.nome)+'</span></td><td class="t">'+esc(x.segmento)+'</td><td>'+fmt((x.ativo||0)/1e9, 1)+'</td>'
      +'<td class="t">'+(x.avaliavel ? '<span class="badge"><i style="background:'+COR_ALERTA[x.alerta]+'"></i>'+x.alerta+'</span>' : '<span class="fraco">sem avaliação</span>')+'</td>'
      +'<td class="t" style="text-align:right" title="'+esc((x.sinais||[]).map(s => NOMES[s]).join(', '))+'">'+(x.avaliavel ? (x.nsin ? x.sinais.map(s => s.toUpperCase()).join(' · ') : '<span class="fraco">nenhum</span>') : '–')+'</td>'
      +'<td>'+pct(x.basileia)+'</td><td>'+pct(x.problematicos)+'</td><td>'+fmt(x.cobertura, 2)+'</td><td>'+pct(x.roe)+'</td></tr>').join('');
  }
  ['fBusca','fTipo','fSeg','fAlerta','fAval'].forEach(id => document.getElementById(id).addEventListener(id==='fBusca'?'input':'change', filtrar));
  document.getElementById('fLimpar').onclick = () => { ['fBusca','fTipo','fSeg','fAlerta'].forEach(id => document.getElementById(id).value=''); document.getElementById('fAval').checked = true; filtrar(); };
  document.querySelectorAll('#tab th[data-k]').forEach(th => th.addEventListener('click', e => { if (e.target.closest('.info')) return; ordem = {k:th.dataset.k, asc: ordem.k===th.dataset.k ? !ordem.asc : th.classList.contains('t')}; filtrar(); }));
  corpo.addEventListener('click', e => { const tr = e.target.closest('tr[data-cod]'); if (tr) abrirFicha(tr.dataset.cod); });
  corpo.addEventListener('keydown', e => { const tr = e.target.closest('tr[data-cod]'); if (tr && e.key==='Enter') abrirFicha(tr.dataset.cod); });
  filtrar();

  const gav = document.getElementById('gaveta'), porCod = new Map(I.map(x => [x.codigo, x]));
  const tabela = (cab, corpoHtml) => '<div class="tabela" style="max-height:none;border:1px solid var(--line);border-radius:8px"><table><thead><tr>'+cab.map((c, i) => '<th'+(i?'':' class="t"')+'>'+c+'</th>').join('')+'</tr></thead><tbody>'+corpoHtml+'</tbody></table></div>';
  let empilhou = false;
  function abrirFicha(cod, daUrl){
    const x = porCod.get(cod); if (!x) return;
    const u = new URL(location.href); u.searchParams.set('inst', cod);
    if (daUrl || document.body.classList.contains('aberta')) history.replaceState(history.state, '', u); else { history.pushState({ficha:1}, '', u); empilhou = true; }
    document.getElementById('gCab').innerHTML = '<div class="kicker">'+esc(x.tipo)+' · '+esc(x.segmento)+' · '+esc(x.consolidacao)+'</div><h2 id="gTitulo">'+esc(x.nome)+'</h2><span class="fraco pequeno">'+esc(x.controle)+(x.uf?' · '+esc(x.uf):'')+' · '+T+' contra '+T1+' ('+per+')</span>';
    const i = x.ind || {}, i1 = x.ind_t1 || {}, ix = x.indices || {}, R = D.reguas, P = (D.pares||{})[x.tipo] || {};
    let h = '';
    if (x.avaliavel) {
      h += '<div class="grade"><div><small>Nível de alerta '+infoBtn('alerta')+'</small><b><span class="badge" style="font-size:1rem"><i style="background:'+COR_ALERTA[x.alerta]+';width:11px;height:11px"></i>'+x.alerta+'</span></b><em>lucro: '+(x.eixos.lucro.length||'nenhum')+' · solidez: '+(x.eixos.solidez.length||'nenhum')+'</em></div>'
        + '<div><small>Basileia '+infoBtn('basileia')+'</small><b>'+pct(i.basileia)+'</b><em>'+T1+': '+pct(i1.basileia)+'</em></div>'
        + '<div><small>Ativos problemáticos '+infoBtn('problematicos')+'</small><b>'+pct(i.problematicos)+'</b><em>'+T1+': '+pct(i1.problematicos)+'</em></div>'
        + '<div><small>ROE anualizado '+infoBtn('roe')+'</small><b>'+pct(i.roe)+'</b><em>'+T1+': '+pct(i1.roe)+'</em></div></div>';
      h += x.nsin ? '<h3>Sinais acesos</h3><ul class="pequeno" style="padding-left:1.1rem;margin:.2rem 0">'+x.sinais.map(s => '<li><b>'+s.toUpperCase()+'</b>'+(ix[s]!=null?' em '+fmt(ix[s], 2):'')+': '+SINAL[s]+' <span class="fraco">('+(x.eixos.lucro.includes(s)?'lucro':'solidez')+')</span></li>').join('')+'</ul>' : '<p class="pequeno muted">Nenhum sinal aceso.</p>';
      const regua = s => s==='bas' ? '< 10,5% ou PL ≤ 0' : s==='bpm' ? '10,5% a 13%' : s==='vrn' ? '> '+fmt(R[s],2)+' e repasse ≥ 50%' : '> '+fmt(R[s],2)+(s==='ipr'?' sem melhora do IAP':s==='iap'?' e ≥ 3%':s==='ica'?' e Basileia < 15%':'');
      h += '<h3>Os oito sinais</h3>'+tabela(['Índice','Valor','Pares '+infoBtn('pares'),'Régua','Aceso'], SINAIS.map(s => '<tr><td class="t"><b>'+s.toUpperCase()+'</b> '+infoBtn(s)+'<br><span class="fraco">'+NOMES[s]+' · '+EIXO_NOME[x.eixos.solidez.includes(s) ? 'solidez' : EIXO[s]]+'</span></td><td>'+(s==='bas' || s==='bpm' ? pct(i.basileia) : fmt(ix[s], 2)+(s==='vrn' && ix.rep!=null ? '<br><span class="fraco">repasse '+pct(ix.rep)+'</span>' : ''))+'</td><td class="fraco">'+(s==='bas' || s==='bpm' ? pct(P.basileia) : fmt(P[s], 2))+'</td><td>'+regua(s)+'</td><td>'+((x.sinais||[]).includes(s) ? '<span class="av">▲ sim</span>' : '<span class="fraco">não</span>')+'</td></tr>').join(''));
    } else {
      h += '<div class="avisos"><b>Sem avaliação.</b> '+esc(x.motivo||'')+'.</div>';
    }
    if (x.ind) {
      const L = [['Basileia','basileia',pct,'basileia'],['Capital principal','capital_principal',pct],['Razão de alavancagem','alavancagem',pct],['Ativos problemáticos','problematicos',pct,'problematicos'],['Inadimplência','inadimplencia',pct],['Cobertura','cobertura',v => fmt(v,2),'cobertura'],['Custo do risco (anual)','custo_risco',pct,'custo'],['ROE (anual)','roe',pct,'roe'],['ROA (anual)','roa',v => pct(v,2)],['Crédito / depósitos','credito_depositos',v => fmt(v,2)],['Liquidez (caixa, aplicações e títulos / ativo)','liquidez',pct],['Não recorrente / receita','nao_recorrente',pct,'vrn']];
      h += '<h3>Retrato nos dois períodos</h3>'+tabela(['Indicador', T, T1], L.map(([n, k, f, g]) => '<tr><td class="t">'+n+(g?' '+infoBtn(g):'')+'</td><td>'+f(i[k])+'</td><td>'+f(i1[k])+'</td></tr>').join(''));
    }
    if (x.fin) {
      const C = [['ativo_total','Ativo total'],['patrimonio_liquido','Patrimônio líquido'],['depositos','Depósitos'],['credito_bruto','Operações de crédito (bruto)'],['pagamentos_pos_bruto','Cartão pós-pago (bruto)'],['carteira_total','Carteira de crédito ativa'],['ativos_problematicos','Ativos problemáticos'],['inadimplencia','Inadimplência'],['perda_esperada_credito','Despesa de perda esperada de crédito'],['resultado_intermediacao','Resultado de intermediação financeira'],['resultado_antes_ir','Resultado antes de impostos'],['lucro_liquido','Lucro líquido']];
      h += '<h3>Números de base</h3><p class="pequeno fraco" style="margin-top:0">R$ milhões. Resultado acumulado no '+per+'.</p>'
        + tabela(['Conta', T, T1, 'Variação'], C.map(([k, n]) => { const a = x.fin.t[k], b = x.fin.t1[k], vr = b ? (a/b-1)*100 : null; return '<tr><td class="t">'+n+'</td><td>'+fmt(a==null?null:a/1e6,2)+'</td><td>'+fmt(b==null?null:b/1e6,2)+'</td><td>'+(vr==null||!isFinite(vr)||Math.sign(a)!==Math.sign(b)?'–':(vr>0?'+':'')+fmt(vr,1)+'%')+'</td></tr>'; }).join(''));
    }
    document.getElementById('gCorpo').innerHTML = h;
    gav.hidden = false; requestAnimationFrame(() => document.body.classList.add('aberta')); document.getElementById('gFechar').focus({preventScroll:true});
  }
  function fecharFicha(viaHistorico){
    if (!document.body.classList.contains('aberta')) return;
    if (!viaHistorico && empilhou && history.state && history.state.ficha) { empilhou = false; history.back(); return; }
    document.body.classList.remove('aberta'); setTimeout(() => { if (!document.body.classList.contains('aberta')) gav.hidden = true; }, 280);
    const u = new URL(location.href); if (u.searchParams.has('inst')) { u.searchParams.delete('inst'); history.replaceState(null, '', u); }
  }
  document.getElementById('gFechar').onclick = () => fecharFicha(); document.getElementById('fundo').onclick = () => fecharFicha();
  document.addEventListener('keydown', ev => { if (ev.key==='Escape') fecharFicha(); });
  addEventListener('popstate', () => { const c = new URLSearchParams(location.search).get('inst'); c ? abrirFicha(c, true) : fecharFicha(true); });
  const inicial = new URLSearchParams(location.search).get('inst'); if (inicial) abrirFicha(inicial, true);
}
fetch('/qualidade/bancos_validacao.json', {cache:'no-cache'}).then(r => r.json()).then(V => {
  const db = x => MESES[x % 100]+'/'+Math.floor(x/100);
  const vezes = v => v==null ? '–' : fmt(v, 1)+'×';
  const tab = (cab, linhas) => '<div class="tabela" style="max-height:none;border:1px solid var(--line);border-radius:8px;margin:.5rem 0 1rem"><table><thead><tr>'+cab.map((c, i) => '<th'+(i?'':' class="t"')+'>'+c+'</th>').join('')+'</tr></thead><tbody>'+linhas.join('')+'</tbody></table></div>';
  const lin = (rot, g) => '<tr><td class="t">'+rot+'</td><td>'+g.n.toLocaleString('pt-BR')+'</td><td>'+pct(g.taxa)+'</td><td>'+vezes(g.lift)+'</td><td>'+(g.droa_mediano==null ? '–' : fmt(100*g.droa_mediano, 2)+' p.p.')+'</td><td>'+pct(g.vira_prejuizo)+'</td></tr>';
  const cab = ['', 'Observações', 'Estresse em 24 meses', 'Contra a média', 'ROA 1 ano depois', 'Lucro vira prejuízo'];
  const caso = c => { const f = d => TD(d.alerta) || ('sem avaliação: '+TD(d.motivo||'')); return '<li><b>'+esc(c.nome)+'</b> ('+esc(TD(c.tipo).toLowerCase())+' em '+dataBR(c.inicio)+'): '+db(202406)+' '+esc(f(c['202406']))+'; '+db(202412)+' '+esc(f(c['202412']))+'.</li>'; };
  document.getElementById('validacao').innerHTML =
    '<p>As regras atuais rodaram sobre '+V.observacoes.toLocaleString('pt-BR')+' observações de '+V.instituicoes.toLocaleString('pt-BR')+' instituições, de '+db(V.periodo[0])+' até '+db(V.periodo[1])+', no plano contábil antigo do IF.data. O desfecho é estresse: Basileia abaixo de 10,5% ou patrimônio negativo nos 24 meses seguintes, o que aconteceu com '+pct(V.taxa_base)+' das observações. O Banco Central não publica a lista histórica de intervenções e liquidações, então estresse de capital é o desfecho disponível; ele não é o mesmo que manipulação de resultado.</p>'
    + '<p><b>Por nível de alerta.</b></p>' + tab(cab, Object.entries(V.niveis).map(([k, g]) => lin(k, g)))
    + '<p><b>Por sinal aceso.</b> No plano antigo, ativos problemáticos foram aproximados pela carteira nos níveis E a H, e o resultado de títulos não separa juros de valor justo. BAS fica de fora: quem já está abaixo do mínimo sai da amostra.</p>'
    + tab(cab, Object.entries(V.sinais).map(([k, g]) => lin(k.toUpperCase()+' <span class="fraco">'+NOMES[k]+'</span>', g)).concat([lin('nenhum sinal', V.sem_sinal)]))
    + '<p>ROA 1 ano depois: variação mediana do ROA do semestre um ano depois, em pontos percentuais. Leitura: o nível Crítico e os sinais de capital (ICA, BPM) separam bem o estresse. A provisão (IPR) não antecipa estresse, mas antecipa queda do lucro, que é o que ela mede; o não recorrente (VRN) antecipa as duas coisas, com poucos casos. Por isso dois ou mais sinais de lucro viram "Lucro a conferir", e não um nível de risco. Cobertura, crescimento e ativos problemáticos quase não separam. A régua do BPM (13%) foi escolhida com estes mesmos dados, então o número dele é otimista. '+pct(V.captura.Normal, 0)+' dos casos de estresse estavam em Normal: a triagem deixa passar muita coisa.</p>'
    + (V.regimes.length ? '<p><b>Liquidações em andamento</b>, com os sinais calculados nos dados de 2024:</p><ul>'+V.regimes.map(caso).join('')+'</ul>' : '')
    + '<p class="fraco">Código em validacao_bancos.py; resultado gerado em '+V.gerado_em+'.</p>';
}).catch(() => { document.getElementById('validacao').innerHTML = '<p>Validação indisponível.</p>'; });
function d3m(v){ const s = v.filter(x => x!=null).sort((a,b) => a-b); return s.length ? (s.length%2 ? s[(s.length-1)/2] : (s[s.length/2-1]+s[s.length/2])/2) : null; }
"""


SITE = "https://www.alissonprata.io"
ANTIGO = "https://beneish.alissonprata.io"
_link_en = i18n.link_en_para(SITE)


def _pagina(modelo: str, js: str, caminho: str) -> str:
    alt = (f'<link rel="alternate" hreflang="pt-BR" href="{SITE}{caminho}"><link rel="alternate" hreflang="en" href="{SITE}/en{caminho}">'
           f'<link rel="alternate" hreflang="x-default" href="{SITE}{caminho}"><meta name="caminho" content="{caminho}">'
           f'<link rel="canonical" href="{SITE}{caminho}">')
    return modelo.replace("__CSS__", CSS + i18n.CSS_IDIOMA).replace("__JS__", js).replace("__ALT__", alt)


def _ingles(pagina: str) -> str:
    """Na versão em inglês, a newsletter do Substack é a de inglês, como no resto do alissonprata.io."""
    return pagina.replace("https://alissonoliveiracfp.substack.com/", "https://financialsyntax.substack.com/")


def main() -> None:
    PUBLICO.mkdir(parents=True, exist_ok=True)
    empresas, bancos = _pagina(HTML, JS, "/qualidade/"), _pagina(HTML_BANCOS, JS_BANCOS, "/qualidade/bancos/")
    (PUBLICO / "index.html").write_text(i18n.finalizar(empresas, False), encoding="utf-8")
    (PUBLICO / "bancos").mkdir(exist_ok=True)
    (PUBLICO / "bancos" / "index.html").write_text(i18n.finalizar(bancos, False), encoding="utf-8")
    _versao_em_ingles(empresas, bancos)
    cabecalhos = [{"key": "Content-Security-Policy", "value": CSP},
                  {"key": "Strict-Transport-Security", "value": "max-age=63072000; includeSubDomains"},
                  {"key": "X-Content-Type-Options", "value": "nosniff"}, {"key": "X-Frame-Options", "value": "DENY"},
                  {"key": "Referrer-Policy", "value": "strict-origin-when-cross-origin"},
                  {"key": "Permissions-Policy", "value": "camera=(), microphone=(), geolocation=(), payment=(), usb=()"}]
    # endereço antigo: tudo vai para www.alissonprata.io/qualidade, menos os .json (o alissonprata.io lê os números daqui)
    # e o próprio /qualidade/, que é por onde o alissonprata.io busca as páginas
    redirecionar = [
        {"source": "/en", "destination": SITE + "/en/qualidade/", "permanent": True},
        {"source": "/qualidade", "destination": SITE + "/qualidade/", "permanent": True},
        {"source": "/en/qualidade", "destination": SITE + "/en/qualidade/", "permanent": True},
        {"source": "/en/:p((?!qualidade(?:/|$))(?!.*\\.json$).*)", "destination": SITE + "/en/qualidade/:p", "permanent": True},
        {"source": "/:p((?!qualidade(?:/|$))(?!en(?:/|$))(?!.*\\.json$).*)", "destination": SITE + "/qualidade/:p", "permanent": True}]
    reescrever = [{"source": "/qualidade/:p(.*)", "destination": "/:p"}, {"source": "/en/qualidade/:p(.*)", "destination": "/en/:p"}]
    (PUBLICO / "vercel.json").write_text(json.dumps({"headers": [{"source": "/(.*)", "headers": cabecalhos}], "redirects": redirecionar,
                                                     "rewrites": reescrever}, indent=2) + "\n", encoding="utf-8")
    # vercel.json da raiz do repositório: sem framework e sem build, publica site/public.
    # Sem ele a Vercel detecta o requirements.txt do app Streamlit e tenta montar um projeto Python.
    raiz = {"framework": None, "installCommand": "echo sem dependencias", "buildCommand": "echo pagina estatica",
            "outputDirectory": "site/public", "headers": [{"source": "/(.*)", "headers": cabecalhos}], "redirects": redirecionar,
            "rewrites": reescrever}
    (PUBLICO.parent.parent / "vercel.json").write_text(json.dumps(raiz, indent=2, ensure_ascii=False) + chr(10), encoding="utf-8")
    print("site/public gerado")


def _versao_em_ingles(empresas: str, bancos: str) -> None:
    """Cópia em inglês em site/public/en/, traduzida pela memória em site/i18n/en.json (ver site/i18n.py)."""
    mem = i18n.Memoria(PUBLICO.parent / "i18n")
    lidos = {n: json.loads((PUBLICO / n).read_text(encoding="utf-8")) for n in ("dados.json", "bancos.json", "eventos.json", "bancos_validacao.json")
             if (PUBLICO / n).exists()}
    d, b = lidos.get("dados.json", {}), lidos.get("bancos.json", {})
    na_tela = ({e.get(k) for e in d.get("empresas", []) for k in ("setor", "alerta", "qualidade", "classificacao")}
               | {f for e in d.get("empresas", []) for f in e.get("flags") or []}
               | {x.get(k) for x in b.get("instituicoes", []) for k in ("tipo", "consolidacao", "controle", "alerta", "motivo")}
               | {c.get("tipo") for c in lidos.get("bancos_validacao.json", {}).get("regimes", [])})
    destino = PUBLICO / "en"
    (destino / "bancos").mkdir(parents=True, exist_ok=True)
    (destino / "index.html").write_text(i18n.finalizar(_ingles(empresas), True, mem, _link_en, na_tela), encoding="utf-8")
    (destino / "bancos" / "index.html").write_text(i18n.finalizar(_ingles(bancos), True, mem, _link_en, na_tela), encoding="utf-8")
    falta = mem.salvar_pendentes()
    if falta:
        print(f"versão em inglês: {falta} trecho(s) sem tradução em site/i18n/pendentes.json (rode site/traduzir.py)")


if __name__ == "__main__":
    main()
