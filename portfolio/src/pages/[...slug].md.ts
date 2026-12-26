// A plain Markdown copy of every page, for readers who are AI assistants.
import type { APIRoute } from 'astro';
import { getCollection } from 'astro:content';

export async function getStaticPaths() {
  return (await getCollection('docs')).map((page) => ({ params: { slug: page.id }, props: { page } }));
}

export const GET: APIRoute = ({ props: { page } }) => {
  const body = (page.body ?? '')
    .replace(/{%\s*linkcard title="([^"]+)" href="([^"]+)" description="([^"]+)"\s*\/%}/g, '- [$1]($2): $3')
    .replace(/{%[^%]*%}\n?/g, '');
  return new Response(`# ${page.data.title}\n\n${page.data.description ?? ''}\n\n${body}`, {
    headers: { 'Content-Type': 'text/markdown; charset=utf-8' },
  });
};
