# Implementation notes

Live preflight rejected a synthetic 65-page PDF at the 64-page render limit. Studio gateway and API are separate Python installations, and the engine has an additional native limit. The 128-page scope is the existing shared page budget extended, subject to the existing size and context guards.
