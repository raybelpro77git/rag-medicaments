import { Alert, Box, Container, LinearProgress, Link, Typography } from '@mui/material'
import { useState } from 'react'
import { poserQuestion, type Resultat } from './api.ts'
import { Avertissement } from './composants/Avertissement.tsx'
import { Exemples, type Exemple } from './composants/Exemples.tsx'
import { Formulaire } from './composants/Formulaire.tsx'
import { Passages } from './composants/Passages.tsx'
import { Reponse } from './composants/Reponse.tsx'
import { trouverRenvois } from './texte.ts'

const DEPOT = 'https://github.com/raybelpro77git/rag-medicaments'

/** Date de l'export des RCP utilisé pour construire la base. */
const DATE_DONNEES = '8 décembre 2026'

/** Toute la page : l'accueil, puis la réponse et ses passages. */
export default function App() {
  const [question, setQuestion] = useState('')
  const [resultat, setResultat] = useState<Resultat | null>(null)
  const [estExemple, setEstExemple] = useState(false)
  const [ouverts, setOuverts] = useState<Set<number>>(new Set())
  const [enAttente, setEnAttente] = useState(false)
  const [erreur, setErreur] = useState<string | null>(null)
  const [restantes, setRestantes] = useState<number | null>(null)

  const cites = resultat ? trouverRenvois(resultat.reponse) : new Set<number>()

  const montrer = (nouveau: Resultat, exemple: boolean) => {
    setResultat(nouveau)
    setEstExemple(exemple)
    // Les passages cités sont ouverts d'emblée : c'est la preuve de la réponse
    setOuverts(trouverRenvois(nouveau.reponse))
    setErreur(null)
  }

  const envoyer = async () => {
    setEnAttente(true)
    setErreur(null)
    // L'ancienne réponse disparaît : elle ne doit pas être lue comme la nouvelle
    setResultat(null)

    try {
      const reponse = await poserQuestion(question)
      setRestantes(reponse.questions_restantes)
      montrer(reponse, false)
    } catch (probleme) {
      setErreur((probleme as Error).message)
    } finally {
      setEnAttente(false)
    }
  }

  const choisirExemple = (exemple: Exemple) => {
    setQuestion(exemple.question)
    montrer(exemple, true)
    window.scrollTo({ top: 0 })
  }

  const retourAccueil = () => {
    setQuestion('')
    setResultat(null)
    setErreur(null)
  }

  const basculer = (numero: number) => {
    const nouveaux = new Set(ouverts)
    if (!nouveaux.delete(numero)) nouveaux.add(numero)
    setOuverts(nouveaux)
  }

  const ouvrirPassage = (numero: number) => {
    setOuverts(new Set(ouverts).add(numero))
    document.getElementById(`passage-${numero}`)?.scrollIntoView({ block: 'start' })
  }

  const formulaire = (
    <Formulaire
      question={question}
      enAttente={enAttente}
      questionsRestantes={restantes}
      changer={setQuestion}
      envoyer={envoyer}
    />
  )

  return (
    <Box sx={{ minHeight: '100vh', display: 'flex', flexDirection: 'column' }}>
      <Avertissement />

      <Container
        component="header"
        sx={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', gap: 2, py: 3 }}
      >
        <Link
          component="button"
          type="button"
          onClick={retourAccueil}
          disabled={enAttente}
          underline="none"
          sx={{ color: 'text.primary', font: 'inherit', fontSize: '1.25rem', fontWeight: 700 }}
        >
          RAG médicaments
        </Link>
        <Link href={DEPOT}>Code et méthode sur GitHub</Link>
      </Container>

      <Container
        component="main"
        maxWidth={resultat ? 'lg' : 'md'}
        sx={{ flexGrow: 1, pt: resultat ? 2 : { xs: 3, md: 8 }, pb: 8 }}
      >
        {resultat ? (
          <Box
            sx={{
              display: 'grid',
              gridTemplateColumns: { xs: 'minmax(0, 1fr)', md: 'repeat(2, minmax(0, 1fr))' },
              gap: 5,
              alignItems: 'start',
            }}
          >
            <Box sx={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
              {formulaire}
              <Box component="section" aria-live="polite">
                <Typography variant="h2" component="h1" sx={{ mb: 2 }}>
                  Réponse
                </Typography>
                <Reponse
                  reponse={resultat.reponse}
                  numeros={resultat.passages.map((passage) => passage.numero)}
                  ouvrirPassage={ouvrirPassage}
                />
                {estExemple && (
                  <Typography sx={{ mt: 2.5, color: 'text.secondary' }}>
                    Exemple enregistré : cette réponse a été préparée à l'avance.
                  </Typography>
                )}
              </Box>
            </Box>
            <Passages
              passages={resultat.passages}
              cites={cites}
              ouverts={ouverts}
              basculer={basculer}
            />
          </Box>
        ) : (
          <Box sx={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
            <Box>
              <Typography variant="h1" sx={{ mb: 1.75, textWrap: 'balance' }}>
                Posez une question sur un médicament
              </Typography>
              <Typography sx={{ fontSize: '1.25rem', maxWidth: 640, color: 'text.secondary' }}>
                La réponse vient des documents officiels (RCP) de 100 médicaments
                courants, avec le passage exact pour la vérifier.
              </Typography>
            </Box>
            {formulaire}
            {enAttente && <LinearProgress aria-label="Recherche en cours" />}
            {erreur && <Alert severity="error" sx={{ fontSize: '1.0625rem' }}>{erreur}</Alert>}
            {!enAttente && <Exemples choisir={choisirExemple} />}
          </Box>
        )}
      </Container>

      <Box
        component="footer"
        sx={{ p: 2.5, borderTop: 1, borderColor: 'divider', textAlign: 'center', color: 'text.secondary' }}
      >
        Source : base de données publique des médicaments, documents du {DATE_DONNEES}.
      </Box>
    </Box>
  )
}
