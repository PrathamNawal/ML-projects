import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import markdoc from '@astrojs/markdoc';
import llmsTxt from 'starlight-llms-txt';

const person = {
  '@context': 'https://schema.org',
  '@type': 'Person',
  name: 'Pratham Nawal',
  jobTitle: 'Senior Product Manager, AI/ML Platform',
  worksFor: { '@type': 'Organization', name: 'PayPal' },
  sameAs: ['https://github.com/PrathamNawal', 'https://www.linkedin.com/in/prathamnawal/', 'https://medium.com/@prathamnawal'],
};

export default defineConfig({
  site: 'https://prathamnawal.github.io',
  base: process.env.BASE_PATH || '/',
  integrations: [
    starlight({
      title: 'Pratham Nawal',
      description: 'Product manager for ML and risk platforms who builds working AI prototypes and measures them honestly.',
      social: [
        { icon: 'github', label: 'GitHub', href: 'https://github.com/PrathamNawal' },
        { icon: 'linkedin', label: 'LinkedIn', href: 'https://www.linkedin.com/in/prathamnawal/' },
      ],
      head: [{ tag: 'script', attrs: { type: 'application/ld+json' }, content: JSON.stringify(person) }],
      sidebar: [
        { label: 'Harness² Lab', items: [{ slug: 'work/harness-lab', label: 'Product story' }, { slug: 'work/harness-lab-design', label: 'Agent design' }] },
        { label: 'Creator Momentum', items: [{ slug: 'work/creator-momentum', label: 'Product story' }] },
      ],
      plugins: [llmsTxt()],
      expressiveCode: { defaultProps: { wrap: true } },
    }),
    markdoc(),
  ],
});
