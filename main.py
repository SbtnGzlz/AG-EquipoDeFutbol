import random, copy, textwrap
from dataclasses import dataclass
from typing import List, Dict, Tuple, Any
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.gridspec as gridspec


#Parametros Iniciales
POPULATION_SIZE = 50
GENERATIONS = 20        #Iteraciones maximas de las generaciones que vamos a hacer
MUTATION_RATE = 0.35    #Probabilidad de mutacion
ELITISM = 1             #El mejor equipo pasa
TOURNAMENT_K = 2        #Se compara entre 2 equipos
BUDGET = 800            #Cantidad maxima de plata que puede valer el equipo para no descontarle puntos
FORMATION = {"GK": 1, "DEF": 4, "MID": 4, "FWD": 2}         #Formacion que tendra el equipo

#Aca simplemente esta el tamaño del recuadro de la app entre otras cosas
BOX_W = 0.205
BOX_H = 0.115
NAME_WRAP = 16
CHANGE_HIGHLIGHT = "#c9f0ff"
ORIGIN_BADGE_FONTSIZE = 7
INFO_FONTSIZE = 9
TOP_BANNER_HEIGHT = 0.10
SIDE_PANEL_WIDTH = 0.32

#Aca simplemente es para comenzar con un equipo aleatorio siempre
RANDOM_SEED = None
if RANDOM_SEED is not None:
    random.seed(RANDOM_SEED); np.random.seed(RANDOM_SEED)

# Aca simplemente definimos los atributos que tendra cada gen del equipo
@dataclass
class Player:
    id: int
    name: str
    position: str
    attack: int
    defense: int
    cost: int

#Aca simplemente ponemos varios nombres y apellidos para que luego se combinen aleatoriamente y los jugadores se llamen diferentes
def generate_pool() -> List[Player]:
    first_names = [
        "Andrés","Sebastián","Emanuel","Juan","Diego","Mateo","Santiago","Alan",
        "Carlos","Javier","Fernando","Jorge","Lucas","Esteban","Alejandro","David",
        "Óscar","Miguel","Marcos","Héctor","Raúl","Iván","Luis","Manuel","Gonzalo",
        "Ricardo","Samuel","Ramiro","Ernesto","Víctor","Rogelio","José","Eduardo",
        "Alberto","Federico","Tomás","Martín","Facundo","Bruno","Leandro","Hugo",
        "Marco","Pablo","Nicolás","Emiliano","Germán","Maximiliano","Gastón","Agustín",
        "Bernardo","Ignacio","Valentín","César","Antonio","Diego Fernando"
    ]
    surnames = [
        "Gómez","Ramírez","Suárez","López","Rodríguez","Martínez","González","Rojas",
        "Castillo","Vargas","Pérez","Díaz","Álvarez","Moreno","Ortiz","Sierra","Córdoba",
        "Pineda","Mejía","Guerra","Molina","Ruiz","Herrera","Cárdenas","Salazar",
        "Brito","Delgado","Cañas","Vanegas","Santos","Benítez","Flores","Arias",
        "Contreras","Silva","Bravo","Medina","Torres","Cruz","Núñez","Vega",
        "Camacho","Ibarra","Quintero","Pacheco","Rincón","Valencia","Herrera-Luna"
    ]
    pool = []; pid = 1
    counts = {"GK":6, "DEF":20, "MID":20, "FWD":14} #Total de jugadores en los 50 equipos iniciales disponibles
    for pos, qty in counts.items():
        for _ in range(qty):
            name = f"{random.choice(first_names)} {random.choice(surnames)}"
            if pos == "GK":
                atk = random.randint(6,35); df = random.randint(55,92)
            elif pos == "DEF":
                atk = random.randint(30,65); df = random.randint(55,92)
            elif pos == "MID":
                atk = random.randint(40,85); df = random.randint(35,80)
            else:
                atk = random.randint(60,96); df = random.randint(20,55)
            cost = max(10, int((0.6*atk + 0.4*df)/1.25) + random.randint(-8,10))
            pool.append(Player(pid, name, pos, atk, df, cost))
            pid += 1
    return pool

#Aca hacemos las sumatorias del equipo para saber sobre su puntaje
def team_cost(team): return sum(p.cost for lst in team.values() for p in lst)
def team_attack(team): return sum(p.attack for lst in team.values() for p in lst)
def team_defense(team): return sum(p.defense for lst in team.values() for p in lst)

def team_chemistry(team):
    players = [p for lst in team.values() for p in lst]
    n = len(players)
    if n < 2: return 0.0
    vecs = [(p.attack/100.0, p.defense/100.0) for p in players]
    def pos_weight(a,b):
        order = ["GK","DEF","MID","FWD"]
        ia, ib = order.index(a.position), order.index(b.position)
        return 1.2 if abs(ia-ib) <= 1 else 1.0
    total = 0.0; wsum = 0.0
    for i in range(n):
        for j in range(i+1, n):
            dist = np.linalg.norm(np.array(vecs[i]) - np.array(vecs[j]))
            sim = max(0.0, 1.0 - dist / np.sqrt(2))
            w = pos_weight(players[i], players[j])
            total += sim * w; wsum += w
    return (total / wsum) * 100.0

def fitness(team):
    atk = team_attack(team); df = team_defense(team); chem = team_chemistry(team)
    cost = team_cost(team); penalty = 0.0
    if cost > BUDGET: penalty = (cost - BUDGET) * 50.0
    return atk + df + chem - penalty

def random_team_with_origin(pool, formation):
    team = {k: [] for k in formation}
    available = pool.copy()
    origin = {}
    for pos, cnt in formation.items():
        candidates = [p for p in available if p.position == pos]
        chosen = random.sample(candidates, k=cnt)
        team[pos] = chosen
        for i,_p in enumerate(chosen):
            origin[(pos,i)] = 'I'
        ids = {p.id for p in chosen}
        available = [p for p in available if p.id not in ids]
    return {'team': repair_team(team, pool, None)[0], 'origin': origin}

def repair_team(team, pool, origin_map: Dict[Tuple[str,int],str] = None):
    if origin_map is None:
        origin_map = {}
    tries = 0
    while team_cost(team) > BUDGET and tries < 500:
        allp = [(p,pos) for pos,lst in team.items() for p in lst]
        most_exp, pos_m = max(allp, key=lambda x: x[0].cost)
        idx = next((i for i,p in enumerate(team[pos_m]) if p.id == most_exp.id), None)
        current_ids = {p.id for lst in team.values() for p in lst}
        candidates = [p for p in pool if p.position == pos_m and p.id not in current_ids and p.cost < most_exp.cost]
        if not candidates:
            break
        repl = random.choice(candidates)
        if idx is not None:
            team[pos_m][idx] = repl
            origin_map[(pos_m, idx)] = 'POOL'
        tries += 1
    return team, origin_map

#A partir de aca hacemos las selecciones, cruces y mutaciones
def tournament(pop, fits, k=TOURNAMENT_K):
    ids = random.sample(range(len(pop)), k)
    best = max(ids, key=lambda i: fits[i])
    return copy.deepcopy(pop[best])

def crossover_with_origin(parentA, parentB, pool):
    a = parentA['team']; b = parentB['team']
    child_team = {k: [] for k in a}; origin = {}
    used = set()
    for pos, cnt in FORMATION.items():
        al = a[pos]; bl = b[pos]
        for i in range(cnt):
            pick = random.choice([0,1])
            candidate = (al[i] if i < len(al) else None) if pick == 0 else (bl[i] if i < len(bl) else None)
            if candidate and candidate.id not in used:
                child_team[pos].append(candidate); origin[(pos,i)] = 'A' if pick==0 else 'B'; used.add(candidate.id)
            else:
                other = (bl[i] if pick==0 and i < len(bl) else al[i] if pick==1 and i < len(al) else None)
                if other and other.id not in used:
                    child_team[pos].append(other); origin[(pos,i)] = 'B' if pick==0 else 'A'; used.add(other.id)
                else:
                    candidates = [p for p in pool if p.position == pos and p.id not in used]
                    if not candidates:
                        chosen = random.choice((al + bl))
                        child_team[pos].append(chosen); origin[(pos,i)] = 'POOL'; used.add(chosen.id)
                    else:
                        c = random.choice(candidates)
                        child_team[pos].append(c); origin[(pos,i)] = 'POOL'; used.add(c.id)
    child_team, origin = repair_team(child_team, pool, origin)
    return {'team': child_team, 'origin': origin}

def mutate_with_origin(indiv: Dict[str,Any], pool):
    team = copy.deepcopy(indiv['team'])
    origin = indiv['origin'].copy()
    if random.random() > MUTATION_RATE:
        return {'team': team, 'origin': origin}, 0
    muts = 0
    nmut = random.choice([1,2])
    for _ in range(nmut):
        pos_choices = [p for p in FORMATION for _ in range(FORMATION[p])]
        pos = random.choice(pos_choices)
        current_ids = {p.id for lst in team.values() for p in lst}
        candidates = [p for p in pool if p.position == pos and p.id not in current_ids]
        if not candidates: continue
        repl = random.choice(candidates)
        idx = random.randrange(len(team[pos]))
        team[pos][idx] = repl
        origin[(pos, idx)] = 'MUT'
        muts += 1
    team, origin = repair_team(team, pool, origin)
    return {'team': team, 'origin': origin}, muts


#A partir de aca es t0d0 en cuanto al dibujo
def team_color_title(team_color): return "Atlético Nacional" if team_color=="green" else "Independiente Medellín"

def format_team_list_for_display(team: Dict[str, List[Player]]) -> List[str]:
    lines = []
    for pos in ["GK","DEF","MID","FWD"]:
        names = [p.name for p in team[pos]]
        lines.append(f"{pos}: " + ", ".join(names))
    return lines

def draw_layout(ax_field, ax_side, individual: Dict[str,Any], gen:int, last_cross:int, last_mut:int, prev_best_team,
                parentA_lines: List[str], parentB_lines: List[str]):
    ax_field.clear(); ax_side.clear()
    team = individual['team']; origin = individual['origin']
    team_color = random.choice(["green","red"]) if False else team_color_global
    ax_field.add_patch(plt.Rectangle((0,0),1,1, color="#eaf7e6" if team_color=="green" else "#f7e6e6"))
    ax_field.set_title(f"Generación {gen} — {team_color_title(team_color)}", fontsize=14, fontweight='bold')
    ax_field.axis('off')

    banner_h = TOP_BANNER_HEIGHT
    ax_field.add_patch(plt.Rectangle((0,1-banner_h),1,banner_h, transform=ax_field.transAxes, color=team_color, alpha=0.5))
    ax_field.text(0.5, 1-banner_h/2, team_color_title(team_color), ha='center', va='center', fontsize=14, fontweight='bold', transform=ax_field.transAxes)
    fval = fitness(team); cost = team_cost(team)
    ax_field.text(0.02, 1-banner_h + 0.02, f"Fitness: {fval:.1f}   Coste: {cost}/{BUDGET}", ha='left', va='bottom', fontsize=9, transform=ax_field.transAxes)

    base_y_top = 1 - banner_h - 0.12
    coords = {
        "GK":[(0.50, base_y_top - 0.65)],
        "DEF":[(0.15, base_y_top - 0.45),(0.37, base_y_top - 0.45),(0.63, base_y_top - 0.45),(0.85, base_y_top - 0.45)],
        "MID":[(0.15, base_y_top - 0.25),(0.37, base_y_top - 0.25),(0.63, base_y_top - 0.25),(0.85, base_y_top - 0.25)],
        "FWD":[(0.35, base_y_top - 0.05),(0.65, base_y_top - 0.05)]
    }

    for pos in ["GK","DEF","MID","FWD"]:
        plist = team[pos]; prev_list = prev_best_team.get(pos, []) if prev_best_team else []
        for i, p in enumerate(plist):
            x,y = coords[pos][i]
            changed = False
            if prev_list and i < len(prev_list):
                changed = (prev_list[i].id != p.id)
            origin_label = origin.get((pos,i), '')
            face = "white"; edge = "black"; lw = 1.4
            if origin_label == 'MUT': edge = "red"; lw = 2.6
            if changed: face = CHANGE_HIGHLIGHT
            rect = plt.Rectangle((x - BOX_W/2, y - BOX_H/2), BOX_W, BOX_H, facecolor=face, edgecolor=edge, linewidth=lw, zorder=2)
            ax_field.add_patch(rect)
            left_x = x - BOX_W/2 + 0.03
            name_lines = textwrap.wrap(p.name, width=NAME_WRAP)
            name_text = "\n".join(name_lines)
            info = f"{name_text}\n{p.position}  A:{p.attack}  D:{p.defense}\nC:{p.cost}"
            ax_field.text(left_x, y, info, ha='left', va='center', fontsize=INFO_FONTSIZE, family='monospace', zorder=3)
            if origin_label:
                bx = x + BOX_W/2 - 0.035; by = y + BOX_H/2 - 0.015
                ax_field.text(bx, by, origin_label, ha='center', va='center', fontsize=ORIGIN_BADGE_FONTSIZE, fontweight='bold',
                              bbox=dict(facecolor='white' if origin_label!='MUT' else 'salmon', edgecolor='black', boxstyle='round,pad=0.2'),
                              zorder=4, clip_on=False)
    ax_field.set_xlim(0,1); ax_field.set_ylim(0,1)

    ax_side.axis('off')
    side_title = "Equipos padres que generaron al equipo actual:"
    block_lines = [side_title, ""]
    block_lines.append("Padre A:")
    block_lines.extend(parentA_lines)
    block_lines.append("")
    block_lines.append("Padre B:")
    block_lines.extend(parentB_lines)
    block_lines.append("")
    block_lines.append("Leyenda:")
    block_lines.append(" A = Attack (ataque)   D = Defense (defensa)")
    block_lines.append(" C = Cost (costo) ")
    block_lines.append("")
    block_lines.append("Etiquetas (tarjetas): I/A/B/POOL/MUT")
    block_lines.append(f"Última gen: cruces {last_cross}, mutaciones {last_mut}")
    block_text = "\n".join(block_lines)
    ax_side.text(-0.35, 0.80, block_text, va='top', ha='left', fontsize=9, family='monospace')

#Apartado principal
def try_maximize_window(fig): #Para que nos salga en pantalla completa
    try:
        mngr = plt.get_current_fig_manager()
        try:
            mngr.window.showMaximized(); return
        except Exception: pass
        try:
            mngr.window.state('zoomed'); return
        except Exception: pass
        try:
            mngr.full_screen_toggle()
        except Exception: pass
    except Exception: pass

def run():
    global team_color_global
    pool = generate_pool()
    team_color_global = random.choice(["green","red"])
    population = [random_team_with_origin(pool, FORMATION) for _ in range(POPULATION_SIZE)]
    #Aca nos aseguramos que cada equipo hijo tenga dos padres (sin contar al primero)
    for ind in population:
        ind.setdefault('parentA', None)
        ind.setdefault('parentB', None)

    plt.ion()
    fig = plt.figure(figsize=(13,9))
    try_maximize_window(fig)
    gs = gridspec.GridSpec(1, 3, width_ratios=[1, 0.03, SIDE_PANEL_WIDTH])
    ax_field = fig.add_subplot(gs[0,0])
    ax_gap = fig.add_subplot(gs[0,1]); ax_gap.axis('off')
    ax_side = fig.add_subplot(gs[0,2])

    best_history = []
    prev_best_team = None
    last_cross_count = 0; last_mut_count = 0

    for gen in range(1, GENERATIONS+1):
        fits = [fitness(ind['team']) for ind in population]
        best_idx = int(np.argmax(fits)); best_ind = population[best_idx]
        best_history.append(fits[best_idx])

        #Aca sacamos los dos equipos que dieron al hijo actual
        parentA = best_ind.get('parentA')
        parentB = best_ind.get('parentB')
        if parentA is None or parentB is None:
            #En caso de ser la generacion inicial o un equipo sin padres se indica
            parentA_lines = ["(sin padres registrados — generación inicial)"]
            parentB_lines = ["(sin padres registrados — generación inicial)"]
        else:
            parentA_lines = format_team_list_for_display(parentA['team'])
            parentB_lines = format_team_list_for_display(parentB['team'])

        #Aca se dibuja al mejor equipo actual y esperamos a que presionen una tecla/click
        draw_layout(ax_field, ax_side, best_ind, gen, last_cross_count, last_mut_count, prev_best_team or {},
                    parentA_lines, parentB_lines)
        plt.pause(0.001)
        fig.canvas.manager.set_window_title(f"Algoritmo Genetico - Equipo de futbol")
        plt.waitforbuttonpress(timeout=-1)

        #Aca se construye una nueva generación
        new_pop = []
        cross_count = 0; mut_count = 0
        ordered = sorted(zip(population, fits), key=lambda x: x[1], reverse=True)
        elites = [copy.deepcopy(x[0]) for x in ordered[:ELITISM]]; new_pop.extend(elites)

        while len(new_pop) < POPULATION_SIZE:
            pa = tournament(population, fits); pb = tournament(population, fits)
            #Creamos el equipo hijo
            child = crossover_with_origin(pa, pb, pool);
            cross_count += 1
            child, muts = mutate_with_origin(child, pool);
            mut_count += muts

            #Aca guardamos a los padres para mostrarlos por texto despues
            def _parent_snapshot(parent):
                #Copiamos su estructura
                snap_team = {}
                for pos in FORMATION:
                    snap_team[pos] = [Player(p.id, p.name, p.position, p.attack, p.defense, p.cost)
                                      for p in parent['team'][pos]]
                snap_origin = parent.get('origin', {}).copy()
                return {'team': snap_team, 'origin': snap_origin}

            child['parentA'] = _parent_snapshot(pa)
            child['parentB'] = _parent_snapshot(pb)

            new_pop.append(child)

        last_cross_count = cross_count; last_mut_count = mut_count
        prev_best_team = best_ind['team']
        population = new_pop

    #Mostramos cual fue el mejor equipo (el de la generacion 20) y la grafica
    fits = [fitness(ind['team']) for ind in population]; best_idx = int(np.argmax(fits)); best_ind = population[best_idx]

    #Conseguimos los padres del ultimo equipo para mostrarlos
    parentA = best_ind.get('parentA')
    parentB = best_ind.get('parentB')
    if parentA is None or parentB is None:
        parentA_lines = ["(sin padres registrados — generación inicial)"]
        parentB_lines = ["(sin padres registrados — generación inicial)"]
    else:
        parentA_lines = format_team_list_for_display(parentA['team'])
        parentB_lines = format_team_list_for_display(parentB['team'])

    plt.ioff()
    figf, (axf_field, axf_bottom) = plt.subplots(2,1, figsize=(10,12), gridspec_kw={'height_ratios':[3,1]})
    try_maximize_window(figf)
    draw_layout(axf_field, axf_bottom, best_ind, GENERATIONS, last_cross_count, last_mut_count, prev_best_team or {},
                parentA_lines, parentB_lines)
    axf_bottom.clear()
    axf_bottom.plot(range(1, len(best_history)+1), best_history, marker='o')
    axf_bottom.set_xlabel("Generación"); axf_bottom.set_ylabel("Fitness mejor individuo")
    axf_bottom.set_title("Evolución del mejor fitness")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    run()
