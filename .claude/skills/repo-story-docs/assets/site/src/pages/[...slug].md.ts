// A plain Markdown copy of every page, for readers who are AI assistants.
import type { APIRoute } from 'astro';
import { getCollection } from 'astro:content';

const data = import.meta.glob<any>('../data/*.json', { eager: true, import: 'default' });
const load = (file: string) => data[`../data/${file}.json`];

const architecture = (_: string, name: string) => {
  const d = load(`${name}.arch`);
  const layers = [d.harness, ...d.layers, d.loop, d.band].filter(Boolean)
    .map((l: any) => `- ${l.name ?? l.title}: ` + l.cards.map((c: any) => `${c.title} (${c.text}${c.flag ? `. ${c.flag}` : ''})`).join('; ')
      + (l.box ? `. ${l.box.title}: ${l.box.text}` : ''));
  const flow = d.flow?.steps.map((f: any, i: number) => `${i + 1}. ${f.title}: ${f.does} This case: ${f.here}`) ?? [];
  return [d.headline, d.subtitle, '', ...layers, '', d.flow?.case ?? '', ...flow].join('\n');
};
const transcript = (_: string, name: string) => load(`${name}.transcript`).steps.map((s: any) => `- ${s.who}: ${s.text}`).join('\n');

export async function getStaticPaths() {
  return (await getCollection('docs')).map((page) => ({ params: { slug: page.id }, props: { page } }));
}

export const GET: APIRoute = ({ props: { page } }) => {
  const body = (page.body ?? '')
    .replace(/{%\s*architecture name="([^"]+)"\s*\/%}/g, architecture)
    .replace(/{%\s*transcript name="([^"]+)"\s*\/%}/g, transcript)
    .replace(/{%\s*linkcard title="([^"]+)" href="([^"]+)" description="([^"]+)"\s*\/%}/g, '- [$1]($2): $3')
    .replace(/{%\s*tabitem label="([^"]+)"\s*%}/g, '### $1')
    // Drop the remaining tags. The leading "{%" must start a line, so braces inside text are kept.
    .replace(/^{%.*%}\n?/gm, '');
  return new Response(`# ${page.data.title}\n\n${page.data.description ?? ''}\n\n${body}`, {
    headers: { 'Content-Type': 'text/markdown; charset=utf-8' },
  });
};
