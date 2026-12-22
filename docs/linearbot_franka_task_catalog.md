# Household, office and classroom tasks

100 tasks across [ten families](../cross_episode_sim/linearbot/families.py) · 50 per robot · 1–4 objects per episode

- **Scope** — Each family has five Mobile Franka and five LinearBot tasks. The five existing Franka tasks count toward its 50. Short display names map to the original IDs below.
- **Object count** — Count each distinct object the robot must move once, including a carried basket or rack and every movable item inside it. Repeated transfers of the same object count once.
- **Exclusions** — Fixed receptacles, fixture doors, drawers, stove controls, untouched stock and distractors are outside the count. Loose contents of carried containers must be explicitly listed.
- **Grasping** — Franka handles one light object at a time. LinearBot can use either hand for small objects and both for heavy or wide loads. Use reachable objects with space for the grippers.
- **Skills** — New goals use navigation, pick, place, open, close and stove operation. Prepare Meal retains the existing microwave controls. Heat only counts while the appliance is active with the food or cookware in place.
- **Completion** — Check requested quantities, physical support or containment and empty grippers. Finish with burners off. Close storage used during new tasks. Existing Franka tasks retain their original success checks.
- **Variations** — Vary object instances, starting rooms, appearances and starting stock. Reset uses a reference image or explicit station inventory. Use readable labels for ownership, orders and dates.
- **Restocking** — Start at or below each target with at least one shortage. The count is the total deficit plus one for a basket if carried. Leave surplus at the source.
- **Status** — This catalog defines tasks. The five existing Franka rows reflect the saved v4 history. Physical validation of proposed variations is separate.

## Existing Mobile Franka tasks

| Display name | Existing task ID |
| --- | --- |
| Set Table | `set_table` |
| Clear Dishes | `clear_and_store` |
| Warm Pots | `warm_two_pots` |
| Prepare Meal | `prepare_and_serve_meal` |
| Sort Groceries | `unpack_and_sort_groceries` |

## 1. Setup

Prepare a workspace for an upcoming activity.

| Robot | Task | Objects | Goal |
| --- | --- | ---: | --- |
| Mobile Franka | **Set Table** | 4 | Set the dining table for two with exactly two bowls and two cups. Add nothing else. |
| Mobile Franka | **Coffee Corner** | 3 | Bring two mugs from the cabinet and a coffee tin from the pantry to the coffee counter. |
| Mobile Franka | **Art Desk** | 3 | Put two paint jars from the shelf and a brush cup from the cabinet on the art desk. |
| Mobile Franka | **Packing Bench** | 4 | Bring a tape dispenser, a stamp and two small cartons to the packing bench. |
| Mobile Franka | **Reading Nook** | 2 | Bring the lantern from the cabinet and the bookmark box from the drawer to the reading table. |
| LinearBot | **Lunch Station** | 3 | Bring a wide cutlery basket to the lunch counter and put a bowl at each of two settings. |
| LinearBot | **Meeting Room** | 4 | Put a water bottle and a cup at each of two seats at the conference table. |
| LinearBot | **Painting Station** | 4 | Bring the supply basket to the easel and place two paint jars and a rinse cup on the side table. |
| LinearBot | **Science Bench** | 3 | Bring the equipment rack to the lab bench and place one sample jar at each of two workstations. |
| LinearBot | **Game Night** | 4 | Carry the game box to the coffee table and set out two token bowls and a dice cup. |

## 2. Reset

Restore a known arrangement after items have moved.

| Robot | Task | Objects | Goal |
| --- | --- | ---: | --- |
| Mobile Franka | **Desk Reset** | 3 | Return the stapler to the drawer, the pen cup to the desk and the mug to the coffee counter. |
| Mobile Franka | **Breakfast Reset** | 3 | Restore the cereal box to the counter, the milk carton to the fridge and the empty fruit bowl to the table. |
| Mobile Franka | **Coffee Reset** | 3 | Put the coffee tin back on the counter, the spare mug in the cabinet and the tea box in the drawer. |
| Mobile Franka | **Studio Reset** | 2 | Swap the two misplaced paint jars back to their color-labeled desks. |
| Mobile Franka | **Guest Reset** | 3 | Return the bedside cup and bottle to the kitchen and restore the alarm clock to the nightstand. |
| LinearBot | **Lab Reset** | 3 | Return the rack to the supply shelf and restore one jar to each of two lab benches. |
| LinearBot | **Classroom Reset** | 4 | Return the materials basket to the teacher’s desk and restore a pencil cup to each of three desks. |
| LinearBot | **Game Reset** | 4 | Return two dice cups and one token box to the game basket, then put the basket back on the shelf. |
| LinearBot | **Workshop Reset** | 4 | Restore the tool case to the bench, the parts basket to the shelf and two glue bottles to the cart. |
| LinearBot | **Lounge Reset** | 3 | Return the snack basket to the pantry and restore the two remotes to their labeled side tables. |

## 3. Cooking

Change the heating state of cookware and complete the requested handoff.

| Robot | Task | Objects | Goal |
| --- | --- | ---: | --- |
| Mobile Franka | **Warm Pots** | 2 | Heat both pots on separate burners for at least 30 seconds each. Turn both burners off, then serve both pots on the dining table. Add nothing else. |
| Mobile Franka | **Side Dish** | 1 | Retrieve the small pan from the cabinet, heat it for 20 seconds and take it to the serving counter. |
| Mobile Franka | **Breakfast Pans** | 2 | Heat two small pans in succession on one burner for 15 seconds each and move both to the breakfast counter. |
| Mobile Franka | **Lunch Choice** | 2 | Heat only the two pans named in the order for 20 seconds each and take them to the pickup counter. |
| Mobile Franka | **Dinner Course** | 2 | Heat the starter for 10 seconds and deliver it before heating the main pan for 25 seconds and serving it. |
| LinearBot | **Family Dinner** | 2 | Heat two large pots on separate burners for 30 seconds each and carry both to the dining table. |
| LinearBot | **Soup Station** | 3 | Heat a stockpot for 30 seconds, move it to the buffet and set out two bowls. |
| LinearBot | **Batch Cooking** | 2 | Heat two large pots in succession on one burner for 20 seconds each and place them on separate cooling stands. |
| LinearBot | **Split Menu** | 2 | Heat the red pot for 20 seconds and the blue pot for 30 seconds. Deliver each to its matching serving station. |
| LinearBot | **Stove Changeover** | 2 | Move the finished pot to the buffet, heat the replacement pot on the freed burner for 30 seconds and take it to the pickup counter. |

## 4. Serving

Deliver complete food and drink orders. Prepare Meal includes heating the meal before serving it.

| Robot | Task | Objects | Goal |
| --- | --- | ---: | --- |
| Mobile Franka | **Prepare Meal** | 2 | Microwave one meal box for at least 30 seconds. Serve it with one cold drink from the fridge at the dining table. Leave the microwave off and both doors closed. |
| Mobile Franka | **Desk Lunch** | 3 | Deliver a lunch box from the fridge and a drink and fruit from the counter to the office desk. |
| Mobile Franka | **Tea Break** | 3 | Bring two mugs from the cupboard and a biscuit box from the pantry to the lounge table. |
| Mobile Franka | **Snack Order** | 3 | Select the two requested fruits and one snack box from a mixed display and serve them at the reading table. |
| Mobile Franka | **Bedside Meal** | 3 | Bring a prepared meal box, a water bottle and a cup to the bedside table. |
| LinearBot | **Group Breakfast** | 4 | Deliver a bread basket with one packaged loaf to the breakfast table and a yogurt cup to each of two diners. |
| LinearBot | **Lunch Orders** | 4 | Deliver the red lunch box and juice to one desk and the blue lunch box and water to the other. |
| LinearBot | **Coffee Service** | 4 | Deliver a basket containing one pastry box to the meeting room and put one mug at each of two settings. |
| LinearBot | **Picnic Lunch** | 4 | Load two meal boxes and a juice bottle into a picnic basket and deliver the basket to the patio table. |
| LinearBot | **Dinner Service** | 3 | Carry the ready pot to the dining table and put one bowl at each of two settings. |

## 5. Sorting

Separate a mixed batch into groups for the next activity. Each group must contain every matching item and no others.

| Robot | Task | Objects | Goal |
| --- | --- | ---: | --- |
| Mobile Franka | **Sort Groceries** | 4 | Put two drinks in the purple basket and two small boxes in the orange basket on the kitchen counter. Keep both baskets in the kitchen with no other contents. |
| Mobile Franka | **Color Match** | 4 | Separate two red and two blue cups onto their matching work mats. |
| Mobile Franka | **Fruit Groups** | 4 | Separate two apples and two oranges from a mixed basket into two labeled bowls. |
| Mobile Franka | **Mail Groups** | 3 | Sort three parcels into the office and classroom baskets according to their labels. |
| Mobile Franka | **Dish Groups** | 4 | Separate two mugs and two handleless cups onto labeled sections of the counter. |
| LinearBot | **Cafeteria Sort** | 4 | Separate two cups, one bowl and one bottle into three labeled baskets on the pickup counter. |
| LinearBot | **Team Colors** | 4 | Sort a red and a blue bottle and a red and a blue snack box into the matching team baskets. |
| LinearBot | **Produce Grades** | 4 | Group two large and two small apples into baskets by matching them to the size examples. |
| LinearBot | **Return Batches** | 4 | Sort two cups and two bowls by owner label into the two baskets at the owners’ counters. |
| LinearBot | **Kit Sorting** | 4 | Separate two paint jars, a glue bottle and a chalk box into three labeled supply baskets. |

## 6. Storage

Put items away in their designated long-term locations.

| Robot | Task | Objects | Goal |
| --- | --- | ---: | --- |
| Mobile Franka | **Clear Dishes** | 4 | Clear both bowls and both cups from the dining table. Store the bowls in a kitchen cabinet and the cups in a drawer. Close both. |
| Mobile Franka | **Cold Storage** | 3 | Put two drink bottles and a sealed meal box from the counter into the fridge. |
| Mobile Franka | **Pantry Storage** | 4 | Put two cereal boxes on the pantry shelf and two spice jars in the kitchen drawer. |
| Mobile Franka | **Office Storage** | 3 | Put the stamp and stapler in the desk drawer and the tape dispenser in the supply cabinet. |
| Mobile Franka | **Toy Storage** | 3 | Put two toy cars in the playroom basket and the puzzle box in the cabinet. |
| LinearBot | **Cookware Storage** | 4 | Put two large pots on the cookware shelf and their two lids in the lid basket. |
| LinearBot | **Grocery Storage** | 4 | Carry a basket containing two bottles and a cereal box to the kitchen. Refrigerate the bottles and put the cereal in the pantry. |
| LinearBot | **Bakeware Storage** | 3 | Put a wide baking pan on the lower shelf and two ingredient tins in the pantry cabinet. |
| LinearBot | **Archive Storage** | 4 | Load three document boxes into the archive basket and put the basket on the records shelf. |
| LinearBot | **Equipment Storage** | 1 | Carry the large equipment case from the classroom to the supply room and store it on the lower shelf. |

## 7. Distribution

Deliver a specified additional quantity to each destination, regardless of existing stock.

| Robot | Task | Objects | Goal |
| --- | --- | ---: | --- |
| Mobile Franka | **Water Round** | 3 | Add one water bottle to each of three office desks. |
| Mobile Franka | **Snack Round** | 4 | Give each of two classroom tables one apple and one snack box. |
| Mobile Franka | **Supply Round** | 3 | Add two glue bottles to the art table and one to the teacher’s desk. |
| Mobile Franka | **Parcel Round** | 3 | Deliver two marked parcels to reception and one to the mailroom. |
| Mobile Franka | **Cup Round** | 4 | Add one cup to each of four dining settings. |
| LinearBot | **Drink Round** | 4 | Add one water bottle and one juice bottle to each of two meeting tables. |
| LinearBot | **Lunch Round** | 4 | Carry a basket with three meal boxes to the classroom. Deliver two boxes to the group table and one to the teacher. |
| LinearBot | **Art Supplies** | 4 | Deliver one empty paint basket and one rinse cup to each of two worktables. |
| LinearBot | **Office Deliveries** | 4 | Bring a mail basket containing three parcels to the office. Give one parcel to each of three labeled desks. |
| LinearBot | **Lab Supplies** | 4 | Add one sample jar and one cup to each of two lab benches. |

## 8. Restocking

Inspect existing stock, fill each shortage to its target and leave surplus supplies at the source.

| Robot | Task | Objects | Goal |
| --- | --- | ---: | --- |
| Mobile Franka | **Cup Refill** | 1–4 | Top up two drink stations to two cups each. |
| Mobile Franka | **Fridge Refill** | 1–4 | Bring the fridge up to two waters and two juices using the pantry supply. |
| Mobile Franka | **Fruit Refill** | 1–3 | Bring the breakroom bowl up to two apples and the reception bowl up to one. |
| Mobile Franka | **Desk Refill** | 1–3 | Bring each of three classroom supply baskets up to one glue bottle. |
| Mobile Franka | **Pantry Refill** | 1–4 | Bring the breakfast shelf up to two cereal boxes and the coffee shelf up to two tins. |
| LinearBot | **Dish Refill** | 1–4 | Bring each of two dining counters up to one bowl and one cup. |
| LinearBot | **Cooler Refill** | 2–4 | Top up the cooler to two waters and one juice. Carry only the missing drinks in a basket and return it empty. |
| LinearBot | **Snack Refill** | 1–4 | Bring each of two snack baskets up to one fruit and one snack box. |
| LinearBot | **Classroom Refill** | 2–4 | Top up the art table to two paint jars and one glue bottle. Carry only the deficit in a basket and return it empty. |
| LinearBot | **Stock Rotation** | 1–4 | Top up two pantry shelves to two cartons each. Use older reserve cartons first. |

## 9. Collection

Gather reusable items from multiple locations at one return point.

| Robot | Task | Objects | Goal |
| --- | --- | ---: | --- |
| Mobile Franka | **Mug Return** | 3 | Collect two mugs from the office desks and one from the lounge at the kitchen returns counter. |
| Mobile Franka | **Headphone Return** | 3 | Gather three boxed headsets from separate desks at the classroom return counter. |
| Mobile Franka | **Supply Pickup** | 3 | Gather one paint jar from each of two art tables and the teacher’s desk at the supply cart. |
| Mobile Franka | **Bottle Return** | 2 | Gather one reusable bottle from the meeting room and one from the office at the refill station. |
| Mobile Franka | **Parcel Pickup** | 3 | Gather one outgoing box from reception and one from each of two desks at the mail counter. |
| LinearBot | **Dish Return** | 4 | Gather two cups and one bowl from two dining tables into a rack. Carry the loaded rack to the wash counter. |
| LinearBot | **Reading Return** | 3 | Gather one story box from each of two reading corners into a basket and deliver it to the library desk. |
| LinearBot | **Lab Pickup** | 4 | Gather one sample jar from each of three benches into a wide basket and bring it to the lab counter. |
| LinearBot | **Sports Pickup** | 3 | Gather one marker cone from each of two team benches into an equipment basket and bring it to the coach’s desk. |
| LinearBot | **Game Pickup** | 4 | Gather one token bowl and two dice cups from two game tables in a basket and bring it to the games counter. |

## 10. Cleaning

Leave a designated area free of waste or used items, with everything removed sent to the appropriate disposal or wash point.

| Robot | Task | Objects | Goal |
| --- | --- | ---: | --- |
| Mobile Franka | **Lunch Cleanup** | 4 | Clear two used bowls to washing and two empty cartons to recycling. Leave the fresh fruit on the table. |
| Mobile Franka | **Desk Cleanup** | 2 | Remove an empty bottle to recycling and a discarded supply box to waste. Keep the pencil cup on the desk. |
| Mobile Franka | **Pantry Cleanup** | 2 | Remove the two expired cartons to waste. Leave in-date cartons on the shelf. |
| Mobile Franka | **Counter Cleanup** | 4 | Clear two used cups to washing and two empty food boxes to recycling. Keep sealed groceries on the counter. |
| Mobile Franka | **Breakroom Cleanup** | 3 | Remove two disposable cups to waste and a reusable mug to washing. Leave the coffee supplies in place. |
| LinearBot | **Cafeteria Cleanup** | 4 | Carry a rack containing a used cup and bowl to washing and remove an empty bottle from the second table to recycling. |
| LinearBot | **Studio Cleanup** | 4 | Remove one empty paint jar to recycling and carry two used rinse cups in a basket to washing. Keep full jars on the bench. |
| LinearBot | **Fridge Cleanup** | 4 | Remove two expired meal boxes to waste and two empty bottles to recycling. Leave fresh food in the fridge. |
| LinearBot | **Stove Cleanup** | 3 | Carry a cooled pan to the wash counter and two empty ingredient containers to recycling. Leave the stove clear and off. |
| LinearBot | **Event Cleanup** | 4 | Put one discarded carton in the recycling basket and one used mug in the wash basket. Deliver both baskets to their stations. |
