// A plain Markdown copy of every page, for readers who are AI assistants.
import type { APIRoute } from 'astro';
import { getCollection } from 'astro:content';
import flow from '../data/harness-flow.json';
import transcript from '../data/harness-transcript.json';

export async function getStaticPaths() {
  return (await getCollection('docs')).map((page) => ({ params: { slug: page.id }, props: { page } }));
}

export const GET: APIRoute = ({ props: { page } }) => {
  const body = (page.body ?? '')
    .replace(/{%\s*linkcard title="([^"]+)" href="([^"]+)" description="([^"]+)"\s*\/%}/g, '- [$1]($2): $3')
    .replace(/{%\s*architecture\s*\/%}/g, `Architecture, as one request. ${flow.case}.\n\n` + flow.steps.map((f, i) => `${i + 1}. ${f.title}: ${f.does} This case: ${f.here}`).join('\n'))
    .replace(/{%\s*transcript\s*\/%}/g, transcript.steps.map((s) => `- ${s.who}: ${s.text}`).join('\n'))
    .replace(/{%\s*tabitem label="([^"]+)"\s*%}/g, '### $1')
    // Drop the remaining tags. The leading "{%" must start a line, so text such as {store_date} is kept.
    .replace(/^{%.*%}\n?/gm, '');
  return new Response(`# ${page.data.title}\n\n${page.data.description ?? ''}\n\n${body}`, {
    headers: { 'Content-Type': 'text/markdown; charset=utf-8' },
  });
};
