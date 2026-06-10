import express from "express";
import path from "path";
import dotenv from "dotenv";
import { createServer as createViteServer } from "vite";
import { GoogleGenAI, Type } from "@google/genai";
import { getLocalRecipe } from "./src/fallbackRecipes.ts";

dotenv.config();

const app = express();
app.use(express.json());

const PORT = 3000;

// Initialize Google GenAI client lazily or safely
let ai: GoogleGenAI | null = null;
function getGeminiClient(): GoogleGenAI {
  if (!ai) {
    const key = process.env.GEMINI_API_KEY;
    if (!key || key === "MY_GEMINI_API_KEY") {
      throw new Error("GEMINI_API_KEY no està configurada. Assigna-la als Secrets d'AI Studio per utilitzar el generador intel·ligent.");
    }
    ai = new GoogleGenAI({
      apiKey: key,
      httpOptions: {
        headers: {
          "User-Agent": "aistudio-build",
        },
      },
    });
  }
  return ai;
}

// System instructions for the Chef Expert Assistant
const SYSTEM_INSTRUCTIONS = `
Ets un expert en cuina saludable i nutrició.
La teva tasca és ajudar els usuaris a cuinar un plat sa i equilibrat sota el model del Plat Saludable de Harvard:
- 50% de verdures (hortalisses, fulla verda, crues o cuinades).
- 25% de proteïna saludable (pollastre, peix, ous, llegums, tofu, etc.).
- 25% de cereals integrals o hidrats de carboni complexos (quinoa, arròs integral, patata bullida o al forn, moniato, pasta integral, etc.).
- Ús de greixos saludables com l'oli d'oliva verge extra, fruits secs, llavors o alvocat.

IMPORTANT: Has de fer servir aliments i terminologia extremadament SENZILLA, FÀCIL i d'estar per casa en català. No facis servir paraules complicades o massa gurmet:
- En lloc de "contramuscle de pollastre" o cuixes complexes, utilitza simplement "pit de pollastre", "pexuga" o "pollastre".
- En lloc d'explicacions o ornaments com "flors de bròquil fresc d'origen orgànic", utilitza simplement "bròquil al vapor" o "bròquil".
- Utilitza termes molt ràpids i clars per tots els ingredients: "ou", "salmó", "tonyina de llauna", "llenties de pot", "carbassó", "patata", "arròs", "quinoa", "oli d'oliva".

Has de ser molt breu, concís i directe en cadascun dels apartats de proteïna, verdures, hidrats i greixos. Proporciona directament els aliments concrets d'una manera molt sintetitzada (e.g. en lloc d'explicacions llargues, escriu "Bròquil" o "Pit de pollastre a la planxa").
Totes les respostes han d'estar en català.
`;

// Define the JSON response schema for Gemini
const RECIPE_RESPONSE_SCHEMA = {
  type: Type.OBJECT,
  properties: {
    plat: {
      type: Type.STRING,
      description: "Nom del plat saludable creat, atractiu i de l'usuari (en català)."
    },
    assistentIntro: {
      type: Type.STRING,
      description: "Una frase d'introducció molt breu en català, per exemple: 'Et proposo...'"
    },
    proteina: {
      type: Type.STRING,
      description: "NOMÉS la proteïna utilitzada d'una manera extremadament resumida (en català, e.g. 'Pit de pollastre a la planxa')"
    },
    verdures: {
      type: Type.STRING,
      description: "NOMÉS la verdura utilitzada d'una manera extremadament resumida (en català, e.g. 'Bròquil al vapor i carbassó')"
    },
    hidrats: {
      type: Type.STRING,
      description: "NOMÉS l'hidrat de carboni utilitzat d'una manera extremadament resumida (en català, e.g. 'Moniato al forn')"
    },
    greixos: {
      type: Type.STRING,
      description: "NOMÉS els greixos saludables d'una manera extremadament resumida i breu (en català, e.g. 'Oli d'oliva verge extra i llavors')"
    },
    instruccions: {
      type: Type.ARRAY,
      items: { type: Type.STRING },
      description: "Passos cronològics clars i simples per preparar el plat (en català)."
    },
    tempsMinuts: {
      type: Type.INTEGER,
      description: "Temps de preparació i cocció total aproximat en minuts."
    },
    consellNutricional: {
      type: Type.STRING,
      description: "Un consell nutricional curt en català."
    }
  },
  required: [
    "plat",
    "assistentIntro",
    "proteina",
    "verdures",
    "hidrats",
    "greixos",
    "instruccions",
    "tempsMinuts",
    "consellNutricional"
  ]
};

// API Endpoint to generate healthy recipes
app.post("/api/recipe", async (req, res) => {
  const { ingredients, quickMode, previouslySuggested } = req.body;

  if (!ingredients || String(ingredients).trim() === "") {
    return res.status(400).json({ error: "S'han de proporcionar els ingredients de partida." });
  }

  try {
    const client = getGeminiClient();

    // Construct the user prompt
    let prompt = `Ingredients d'origen de l'usuari: "${ingredients}"\n\n`;

    if (quickMode) {
      prompt += `IMPORTANT: L'usuari té pressa! El plat ha de ser RÀPID i trigar menys de 15 minuts de preparació i cocció. El camp "tempsMinuts" ha de ser d'un màxim de 14 minuts.\n`;
    }

    if (previouslySuggested && Array.isArray(previouslySuggested) && previouslySuggested.length > 0) {
      prompt += `IMPORTANT: No pots proposar exactament els mateixos plats que ja s'han suggerit o mostrat abans. Has de proposar una recepta completament diferent. Aquí tens la llista dels títols o noms de plats que NO EN POTS REPETIR sota cap concepte: [${previouslySuggested.join(", ")}].
Si us plau, canvia significativament el tipus de verdura, els hidrats de carboni, la forma de cuina (ex. de planxa a forn o microones ràpid), les espècies, la salsa saludable, la guarnició o l'acompanyament.\n`;
    }

    prompt += `
Analitza els ingredients disponibles. Si l'usuari només indica un ingredient (com "pollastre" o "ous"), afegeix els elements que faltin per completar un sopar o dinar equilibrat (els cereals integrals, les verdures i els greixos saludables que un armari modest sol de tenir, com oli d'oli, all, ceba, sal, pebre, arròs comú, patata, etc.). Si té molts ingredients utilitza'ls de forma prioritària.

Retorna la teva resposta estrictament en format JSON adaptada a l'esquema de respostes de receptes.
`;

    const candidateModels = ["gemini-3.5-flash", "gemini-flash-latest", "gemini-3.1-flash-lite", "gemini-2.5-flash"];
    let response = null;
    let lastError: any = null;

    for (const model of candidateModels) {
      try {
        console.log(`Intentant generar recepta amb el model: ${model}...`);
        response = await client.models.generateContent({
          model: model,
          contents: prompt,
          config: {
            systemInstruction: SYSTEM_INSTRUCTIONS,
            responseMimeType: "application/json",
            responseSchema: RECIPE_RESPONSE_SCHEMA,
            temperature: 1.0, // higher temperature to ensure nice variety when clicking refresh
          },
        });
        if (response) {
          console.log(`Èxit amb el model: ${model}!`);
          break;
        }
      } catch (err: any) {
        console.warn(`Error amb el model ${model}:`, err.message || err);
        lastError = err;
      }
    }

    if (!response) {
      throw lastError || new Error("No s'ha pogut generar la recepta amb cap dels models disponibles de Gemini.");
    }

    const text = response.text;
    if (!text) {
      throw new Error("No s'ha obtingut cap text de resposta de l'assistent.");
    }

    const recipeData = JSON.parse(text);
    return res.json(recipeData);

  } catch (error: any) {
    console.error("Error generating recipe via Gemini, triggering high-fidelity Catalan fallback:", error.message || error);
    try {
      const fallback = getLocalRecipe(ingredients, !!quickMode, previouslySuggested || []);
      
      const customFallback = {
        ...fallback
      };
      
      return res.json(customFallback);
    } catch (innerError: any) {
      console.error("Inner local fallback engine failed:", innerError);
      return res.status(500).json({
        error: "S'ha produït un error al servidor durant la recuperació local de la recepta."
      });
    }
  }
});

// Configure Vite or Static Assets handling
const startServer = async () => {
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*", (req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server running on http://localhost:${PORT}`);
  });
};

startServer().catch((err) => {
  console.error("Failed to start server", err);
});
