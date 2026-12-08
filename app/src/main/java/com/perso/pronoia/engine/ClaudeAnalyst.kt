package com.perso.pronoia.engine

import com.anthropic.client.okhttp.AnthropicOkHttpClient
import com.anthropic.errors.AnthropicServiceException
import com.anthropic.errors.RateLimitException
import com.anthropic.errors.UnauthorizedException
import com.anthropic.models.messages.Message
import com.anthropic.models.messages.MessageCreateParams
import com.anthropic.models.messages.OutputConfig
import com.anthropic.models.messages.StopReason
import com.anthropic.models.messages.WebSearchTool20250305
import com.anthropic.models.messages.WebSearchTool20260209
import com.perso.pronoia.data.ModelOption
import org.json.JSONObject
import java.time.Duration
import java.time.ZoneId
import java.time.ZonedDateTime
import java.time.format.DateTimeFormatter

/** Résultat brut de l'analyse IA. */
data class AiResult(val json: JSONObject, val costUsd: Double, val searches: Long)

/**
 * Analyste : Claude + recherche web (blessures, compos, forme, stats, H2H, avis de pronostiqueurs).
 * Il ne fait que proposer des probabilités ; la catégorie est décidée ensuite par des règles strictes
 * dans [Categorizer], pour ne jamais surévaluer un pari.
 */
class ClaudeAnalyst(private val apiKey: String, private val model: ModelOption, private val maxSearches: Int) {

    fun analyze(candidates: List<Candidate>, lookaheadHours: Int, leaguesLabel: String): AiResult {
        val client = AnthropicOkHttpClient.builder()
            .apiKey(apiKey)
            .timeout(Duration.ofMinutes(9))
            .build()

        val now = ZonedDateTime.now(ZoneId.of("Europe/Paris")).format(DateTimeFormatter.ofPattern("EEEE d MMMM yyyy HH:mm"))
        val userPrompt = buildString {
            appendLine("Date/heure actuelle (Paris) : $now.")
            if (candidates.isNotEmpty()) {
                appendLine("Voici les paris candidats pour les $lookaheadHours prochaines heures, avec les VRAIES cotes actuelles des bookmakers :")
                candidates.forEach { appendLine(it.describe()) }
                appendLine()
                appendLine("Analyse en priorité les candidats les plus prometteurs (pas besoin de tous les chercher). " +
                    "Utilise le champ candidateId pour chaque pick retenu. Ne propose que des paris de cette liste.")
            } else {
                appendLine("Aucune cote fournie (pas de clé The Odds API). Trouve toi-même via la recherche web les matchs des " +
                    "$lookaheadHours prochaines heures dans : $leaguesLabel, ainsi que des cotes actuelles réalistes " +
                    "(indique le bookmaker). candidateId = null.")
            }
            appendLine()
            appendLine("Commence OBLIGATOIREMENT par utiliser l'outil de recherche web (blessures, compos, forme) " +
                "sur les matchs les plus prometteurs, PUIS termine par le JSON demandé. " +
                "Ne réponds pas uniquement à partir des cotes.")
        }

        val builder = MessageCreateParams.builder()
            .model(model.id)
            .maxTokens(16000L)
            .system(SYSTEM_PROMPT)
            .outputConfig(OutputConfig.builder().effort(OutputConfig.Effort.MEDIUM).build())
            .addUserMessage(userPrompt)

        if (model.id.contains("haiku")) {
            builder.addTool(WebSearchTool20250305.builder().maxUses(maxSearches.toLong()).build())
        } else {
            builder.addTool(WebSearchTool20260209.builder().maxUses(maxSearches.toLong()).build())
        }

        var inTok = 0L
        var outTok = 0L
        var searches = 0L
        var last: Message? = null
        var rounds = 0
        var nudged = false
        val allText = StringBuilder()
        try {
            while (true) {
                val response = client.messages().create(builder.build())
                last = response
                // Avec la recherche web, la réponse est découpée en plusieurs blocs de texte (autour des citations) :
                // on les recolle SANS séparateur, sinon un "\n" ajouté au milieu d'une chaîne casse le JSON.
                allText.append(response.content().mapNotNull { b -> b.text().map { it.text() }.orElse(null) }.joinToString(""))
                allText.append("\n")
                val u = response.usage()
                inTok += u.inputTokens() + (u.cacheCreationInputTokens().orElse(0L)) + (u.cacheReadInputTokens().orElse(0L))
                outTok += u.outputTokens()
                searches += u.serverToolUse().map { it.webSearchRequests() }.orElse(0L)
                rounds++
                val stop = response.stopReason().orElse(null)
                // La recherche web peut mettre le tour en pause : on relance avec la réponse partielle.
                if (stop == StopReason.PAUSE_TURN && rounds < 6) {
                    builder.addMessage(response)
                    continue
                }
                // Filet de sécurité : si l'IA a répondu sans aucune recherche web, on lui demande une fois de les faire.
                if (searches == 0L && !nudged && stop == StopReason.END_TURN && rounds < 6) {
                    nudged = true
                    builder.addMessage(response)
                    builder.addUserMessage(
                        "Tu n'as fait AUCUNE recherche web. Fais maintenant 2 à 3 recherches larges (blessés, compos, " +
                            "forme) couvrant les matchs les plus prometteurs, puis renvoie le JSON complet mis à jour."
                    )
                    continue
                }
                break
            }
        } catch (e: UnauthorizedException) {
            throw IllegalStateException("Clé API Anthropic invalide.")
        } catch (e: RateLimitException) {
            throw IllegalStateException("Limite de requêtes Anthropic atteinte, réessaie plus tard.")
        } catch (e: AnthropicServiceException) {
            throw IllegalStateException("Erreur API Anthropic (${e.statusCode()}) : ${e.message}")
        }

        val cost = inTok / 1e6 * model.inPerM + outTok / 1e6 * model.outPerM + searches * 0.01
        val response = last ?: throw IllegalStateException("Aucune réponse de l'IA.")

        if (response.stopReason().orElse(null) == StopReason.REFUSAL) {
            throw IllegalStateException("L'IA a refusé de répondre à cette requête.")
        }

        // On cherche le DERNIER JSON de tous les tours (après une relance, c'est la version mise à jour).
        val text = allText.toString()
        val json = extractJson(text) ?: throw IllegalStateException(
            if (response.stopReason().orElse(null) == StopReason.MAX_TOKENS) "Réponse IA coupée (trop longue), relance l'analyse."
            else "Réponse IA illisible (pas de JSON). Fin : ${text.takeLast(200)}"
        )
        return AiResult(json, cost, searches)
    }

    private fun extractJson(text: String): JSONObject? {
        val fenced = Regex("```(?:json)?\\s*(\\{[\\s\\S]*?\\})\\s*```").findAll(text).lastOrNull()?.groupValues?.get(1)
        // Sans bloc ```json : on part de l'accolade qui précède le DERNIER "summary".
        val start = text.lastIndexOf("\"summary\"").let { if (it > 0) text.lastIndexOf('{', it) else text.indexOf('{') }
        val end = text.lastIndexOf('}')
        val raw = if (start >= 0 && end > start) text.substring(start, end + 1) else null
        for (c in listOfNotNull(fenced, raw)) {
            val parsed = runCatching { JSONObject(c) }.getOrNull()
            if (parsed != null) return parsed
        }
        return null
    }

    companion object {
        val SYSTEM_PROMPT = """
Tu es un analyste de paris sportifs (football et basket) extrêmement rigoureux et honnête. Ton utilisateur préfère
ne RIEN parier plutôt que suivre un conseil approximatif. Aucun pari n'est jamais certain : tes probabilités doivent
être calibrées (si tu dis 80 %, ce type de pari doit passer 8 fois sur 10).

Méthode : tu DOIS utiliser l'outil de recherche web avant de conclure. Les recherches coûtent cher : fais-en peu
mais larges. Regroupe plusieurs matchs par recherche (ex. « blessés suspendus Premier League ce week-end »,
« NBA injury report today »), ne cherche que les matchs les plus prometteurs, et ne refais pas une recherche déjà faite :
1. Absences : blessés, suspendus, joueurs ménagés, compositions probables (NBA : rapport de blessures, back-to-back, repos).
2. Forme récente (5-10 derniers matchs), stats domicile/extérieur, buts/points marqués et encaissés, xG si dispo.
3. Confrontations directes récentes, enjeu (classement, coupe d'Europe à venir, rotation probable), calendrier/fatigue.
4. Avis des pronostiqueurs reconnus / tipsters professionnels et mouvements de cotes (argent "sharp") si tu en trouves.
5. Compare ta probabilité à la probabilité du marché fournie. Le marché est très efficace : ne t'en écarte fortement
   que si tu as une information concrète (ex : star absente non intégrée dans la cote).

Règles strictes :
- N'invente JAMAIS une stat, une blessure ou une source. Si tu n'as pas pu vérifier, mets dataQuality = "low".
- redFlags : tout ce qui peut faire capoter le pari (rotation, météo, enjeu nul, info contradictoire, match amical...).
- Ne retiens que les paris que tu recommanderais vraiment (0 à 12). Une liste vide est une réponse valable.
- Écris en français, de façon concise.

Termine OBLIGATOIREMENT ta réponse par un unique bloc ```json contenant exactement :
{
  "summary": "2-3 phrases sur le contexte global de la période",
  "picks": [
    {
      "candidateId": "C3 ou null",
      "sport": "football ou basket",
      "league": "...",
      "match": "Équipe A vs Équipe B",
      "kickoff": "date/heure ISO UTC",
      "market": "ex: 1N2, Vainqueur du match, Total buts 2.5, Handicap...",
      "selection": "ex: Victoire PSG",
      "odds": 1.45,
      "bookmaker": "...",
      "probability": 0.82,
      "dataQuality": "high | medium | low",
      "redFlags": ["..."],
      "keyFactors": ["3 à 5 éléments chiffrés"],
      "proOpinion": "ce que disent les pronostiqueurs/tipsters, ou 'non trouvé'",
      "reasoning": "3-4 phrases",
      "sources": ["https://..."]
    }
  ]
}
""".trimIndent()
    }
}
