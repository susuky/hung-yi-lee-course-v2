def p1_main(seed = "r10"):
    
    p1_list = list()
    p1_list = get_p1(seed)
        
    p1_list_converted = convert_p1(p1_list)
    start_time = time.time()
    for i in range(len(p1_list)):
      
        # if(i!=230):
        #     continue
        graph = nx.DiGraph(p1_list[i])
        has_cycle = True
        try:
            res = nx.find_cycle(graph)
        except:
            has_cycle = False
        if p1_has_cycle(p1_list_converted[i]) != has_cycle:
            print('Bug in the {}th graph. P1.'.format(i))
        else : 
            print('The {}th graph AC.'.format(i))
    print("--- Execution time for p1: %7f seconds ---" % (time.time() - start_time))
def p2_main(the_seed = "r10"):
    p2_list = list()
    p2_list = get_p2(the_seed)
        
    p2_list_converted = convert_p2(p2_list)
    start_time = time.time()
    for i in range(len(p2_list)):
        graph = nx.DiGraph(p2_list[i])
        has_cycle = True
        try:
            res = nx.find_cycle(graph)
        except:
            has_cycle = False
        if p2_has_cycle(p2_list_converted[i]) != has_cycle:
            print('Bug in the {}th graph. P2.'.format(i))
        else : 
            print('The {}th graph AC.'.format(i))
    print("--- Execution time for p2: %7f seconds ---" % (time.time() - start_time))