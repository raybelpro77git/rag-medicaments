import { expect, test } from 'vitest'
import { decouperLigne, trouverRenvois } from './texte.ts'

test('le gras et les renvois sont séparés du texte', () => {
  expect(decouperLigne('Prendre **le matin** [1].')).toEqual([
    { type: 'texte', contenu: 'Prendre ' },
    { type: 'gras', contenu: 'le matin' },
    { type: 'texte', contenu: ' ' },
    { type: 'renvoi', numero: 1 },
    { type: 'texte', contenu: '.' },
  ])
})

test('un renvoi en gras reste un renvoi', () => {
  expect(decouperLigne('**[2]**')).toEqual([{ type: 'renvoi', numero: 2 }])
})

test('un renvoi peut citer plusieurs passages', () => {
  expect([...trouverRenvois('Voir [1, 3] et [4-5].')]).toEqual([1, 3, 4, 5])
})

test('une plage absurde ne bloque pas la page', () => {
  expect(trouverRenvois('[1-999999]').size).toBe(2)
})

test('du HTML reste du simple texte', () => {
  const piege = '<img src=x onerror=alert(1)>'
  expect(decouperLigne(piege)).toEqual([{ type: 'texte', contenu: piege }])
})

test('un signe * seul est gardé', () => {
  expect(decouperLigne('2 * 3 mg')).toEqual([{ type: 'texte', contenu: '2 * 3 mg' }])
})
