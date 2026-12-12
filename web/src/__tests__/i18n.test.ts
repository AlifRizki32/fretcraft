import { describe, expect, it } from 'vitest';
import { TRANSLATIONS, translate, type TranslationKey } from '../i18n/translations';

describe('i18n — Bilingual ID / EN Completeness', () => {
  it('has identical translation key sets across id and en with zero empty entries', () => {
    const idKeys = Object.keys(TRANSLATIONS.id).sort();
    const enKeys = Object.keys(TRANSLATIONS.en).sort();
    expect(idKeys).toEqual(enKeys);
    expect(idKeys.length).toBeGreaterThan(60);

    for (const key of idKeys as TranslationKey[]) {
      expect(translate('id', key).trim().length).toBeGreaterThan(0);
      expect(translate('en', key).trim().length).toBeGreaterThan(0);
    }
  });

  it('explicitly preserves dual-track licensing and RWCP disclosure in both languages', () => {
    expect(translate('id', 'model.trackB')).toContain('MIT');
    expect(translate('en', 'model.trackB')).toContain('MIT');
    expect(translate('id', 'model.trackA')).toContain('CC BY-NC-SA 4.0');
    expect(translate('en', 'model.trackA')).toContain('CC BY-NC-SA 4.0');
    expect(translate('id', 'credits.rwcpNoticeBody')).toContain('18');
    expect(translate('en', 'credits.rwcpNoticeBody')).toContain('18');
    expect(translate('id', 'model.runtimeBadge')).toContain('numThreads=1');
    expect(translate('en', 'model.runtimeBadge')).toContain('COOP/COEP Off');
  });
});
