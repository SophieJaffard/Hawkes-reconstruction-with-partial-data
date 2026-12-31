import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
import networkx as nx
from itertools import permutations
import pyreadr

def create_edges(nI,p,q, autoexcit = False, autoinhib = False):
    """
    Creates a random graph with nI nodes, with a proportion q of excitatory neurons and 1-q of inhibitory neurons. For every i != j, the probability to have an edge i -> j is p. 
    If autoexcit is True, there is also a probability p to have autoexcitation. If autoinhib is True, there is a probability p to have autoinhibition.
    nI : integer, number of nodes
    p : probability to have an edge
    q : proportion of excitatory neurons
    output : numpy matrix (nI,nI) containing the random graph
    """
    edges = np.zeros((nI,nI))
    for i in range(nI):
        for j in range(nI):
            x = stats.bernoulli.rvs(p)
            if x == 1:
                if i == j:
                    if autoexcit :
                        edges[i,j] = 1
                    elif autoinhib : 
                        edges[i,j] = -1
                else :  
                    if (i <= int((1-q)*nI)) and (q < 1):
                        edges[i,j] = -1
                    else:
                       edges[i,j] = 1
    return edges

def permute_matrix(A):
    """
    Given a square matrix A (n,n), choose a random permutation sigma
    and return the matrix B (n,n) where B[i,j] = A[sigma(i), sigma(j)].
    """
    n = A.shape[0]
    sigma = np.random.permutation(n)
    B = A[np.ix_(sigma, sigma)]
    return B

def create_inter_functions(edges, g_excit, g_inhib):
    """
    Parameters :
    edges : numpy matrix (nI,nI)
    g_excit : numpy vector (A)
    g_inhib : numpy vector (A)
    Output : 
    g numpy tensor (nI,nI,A), contains the interaction functions, such that g[i,j,s] = edges[i,j] * g_excit[s] if positive edge, or g[i,j,s] = edges[i,j] * g_inhib if negative edge
    """
    A = g_excit.shape[0]
    nI = edges.shape[0]
    g = np.zeros((nI,nI,A))
    for i in range(nI):
        for j in range(nI):
            if edges[i,j] > 0 :
                g[i,j,:] = edges[i,j] * g_excit
            elif edges[i,j] < 0 :
                g[i,j,:] = edges[i,j]  * g_inhib
    return g

def Hawkes_multivariate(mu, g, T, warm_up):
    """
    Parameters :
    mu : numpy array (nI), contains the spontaneous rates
    g : numpy matrix (nI,nI,A) contains the interaction functions (can be negative or positive)
    T : int, number of time steps of the simulation
    warm_up : int, number of warm up time steps

    Output: network activity (nI, T + 2A)
    """
    nI = mu.shape[0]
    A = g.shape[2]
    X = np.zeros((nI, A + warm_up + T))
    for t in range(1, A+1):
        prob = mu + np.einsum('jis,js -> i',g[:,:,t-1::-1],X[:,:t])
        prob = np.clip(prob, 0, 1)
        X[:,t] = stats.bernoulli.rvs(prob)
    for t in range(A+1,T+warm_up):
        prob = mu + np.einsum('jis,js -> i', g[:,:,A::-1],X[:,t-A:t])
        prob = np.clip(prob, 0, 1)
        X[:,t] = stats.bernoulli.rvs(prob)
    return X[:, A+warm_up:]

def estim_var(X, T, B):
    """
    Parameters:
    X : numpy matrix (nI,T' + 2A) with T' > T. 
    T : number of time steps used to compute the estimate
    B : delay until which the covariance is estimated
    Output:
    V : numpy tensor (nI,nI,B+1) 
    such that $V(i,j,h) = \sum_{t=O}^{T-1} X^i_t X^j_{t+h} / T - (\sum_{t=0}^{T-1} X^i_t / T)(\sum_{t=0}^{T-1} X^j_t / T)$
    """
    nI = X.shape[0]
    p_hat = np.zeros((1,nI))
    p_hat[0,:] = np.sum(X[:,:T], axis = 1)/T
    V = np.zeros((nI,nI,B+1))
    for h in range(B+1):
        V[:,:,h] = (np.einsum('is,js -> ij', X[:,:T], X[:,h:T+h])/ T) - np.dot(p_hat.T,p_hat)
    return V

def Star(V, g): 
    """
    Compute the convolution $V \star g_w$

    Parameters :
    V : numpy tensor (nI, nI, B+1)
    g : numpy tensor (nI, nI, A)

    Output : numpy tensor (nI,nI,B)
    """
    nI = g.shape[0]
    A = g.shape[2]
    B = V.shape[2] - 1
    
    res = np.zeros((nI, nI, B))
    
    for u in range(B):
        for s in range(A):
            if u - s >= 0:
                res[:, :, u] += np.einsum('jk,ki->ji', V[:, :, u - s], g[:, :, s])
            else:
                res[:, :, u] += np.einsum('kj,ki->ji', V[:, :, s - u], g[:, :, s])
    return res

def transpose_star(X, g):
    """
    Compute the transposition of the convolution product $\star$
    Parameters :
    X : numpy tensor (nI, nI, B)
    g : numpy tensor (nI, nI, A)
    Output : numpy tensor (nI, nI, B+1)
    """
    nI = g.shape[0]
    B = X.shape[2]
    A = g.shape[2]
    res = np.zeros((nI, nI, B+1))

    for l in range(B):
        # First condition: u >= l and u <= l + A - 1
        u_range_1 = np.arange(l, min(B, l + A))  # Values of u that satisfy the first condition
        for u in u_range_1:
            res[:, :, l] += np.einsum('ji,ki->jk', X[:, :, u], g[:, :, u - l])

        # Second condition: 1 <= l <= A-1 and -l <= u <= A-l-1
        if 1 <= l < A:
            u_range_2 = np.arange(max(0, -l), A - l)  # Values of u that satisfy the second condition
            for u in u_range_2:
                res[:, :, l] += np.einsum('ki,ji->jk', X[:, :, u], g[:, :, u + l])

    return res

def grad1_V(V,g):
    """
    Compute the gradient in V of the function $||V_1 - V\star g_w||^2$ given by $2(V_1 - V\star g)_0 - 2L_g^T(V_1 - V\star g)$ 
    input : V numpy tensor (nI,nI,B+1), g numpy matrix (nI, nI, A)
    output : numpy tensor (nI,nI,B+1)
    """
    Vg = Star(V,g)
    V_1 = V[:,:,1:]
    nI = g.shape[0]
    B = V.shape[2] - 1
    U = np.zeros((nI,nI,B+1))
    U[:,:,1:] = V_1 - Vg
    res = 2* U - 2 * transpose_star(V_1 - Vg, g)
    return res

def grad2_V(V, U, ind_F):
    """
    Compute the gradient in V of the function $||V - U||^2$ given by $2[V_{\vert_F} - U]_I$. 
    input : 
    V numpy tensor (nI,nI,B+1)
    g numpy tensor (nI, nI, A)
    U numpy tensor (nF,nF,B+1) 
    ind_F numpy array (nF): indexes of neurons in F
    output : numpy tensor (nI,nI,B+1)
    """
    nI = V.shape[0]
    B = V.shape[2] - 1
    res = np.zeros((nI,nI,B+1))
    #res[ind_F,ind_F,:] = 2*(V[ind_F,ind_F,:] - U)
    sub_mat = np.ix_(ind_F, ind_F, np.arange(B+1))
    res[sub_mat] = 2*(V[sub_mat] - U)
    return res


def grad1_w(V,G,gw): #vectorized, renvoie pareil que grad1_b_glouton
    """
    Input :
    V : numpy tensor (nI,nI,B+1)
    G : numpy matrix (n,A) containing every interaction function where G[i,:] is the ith interaction function
    gw : numpy tensor (nI,nI,A)
    Output : 
    numpy tensor (n,nI,nI), gradient in w of $||V_1 - V \star g_w||^2$ 
    """
    nI = V.shape[0]
    B = V.shape[2]-1
    A = G.shape[1]
    V1 = V[:,:,1:]
    U = V1 - Star(V,gw)
    n = G.shape[0]
    res = np.zeros((n,nI,nI))
    M = np.zeros((n,nI,nI,B))
    for u in range(B):
        for s in range(A):
            M[:,:,:,u] += np.einsum('ji,l->lji', V[:,:,u-s],G[:,s])
    #res = np.einsum('jis,ljks->lik', U,M)
    res = np.einsum('jis,ljks->lki', U,M)
    return -2 * res

def grad3_w(p,nu,Gw,G):
    """
    Parameters
    p : numpy vector (nI)
    nu : numpy vector (nI)
    Gw : numpy matrix (nI, nI) precomputed, Gw = np.einsum('lij, ls ->  ji', w, G) where G (n,A) contains the interaction functions
    G : numpy matrix (n, A)
    Output : 
    numpy tensor (n,nI,nI), gradient in w of $||(I_d - \sum_{s=1}^A g(s)w)p - \nu||^2$
    """
    nI = p.shape[0]
    Y = - 2 *((np.identity(nI) - Gw)@p - nu ) # (nI), same notation as in overleaf
    return np.einsum('j,i,ls ->lji ', p, Y, G)

def grad1_p(p,w,nu,Gw): 
    """
    Parameters
    p : numpy vector (nI)
    w : numpy tensor (n,nI,nI)
    nu : numpy vector (nI)
    Gw : numpy matrix (nI, nI) precomputed, Gw = np.einsum('lij, ls ->  ji', w, G) where G (n,A) contains the interaction functions
    Output : 
    numpy vector (nI), gradient in p of $||(I_d - \sum_{s=1}^A g(s)w)p - \nu||^2$
    """
    nI = w.shape[1]
    #Gb = np.einsum('lij, ls ->  ji', b, G) #same notation as in overleaf
    A = np.identity(nI) - Gw
    return 2 * np.transpose(A) @ (A @ p - nu)

def SoftThreshold(theta,lamb):
    """
    Compute soft thresholding operator: tensor same size as theta, component i is sign(theta_i) * max(|theta_i| - lamb , 0)

    Input: 
    theta : numpy tensor (n,nI,nI)
    lamb : float

    Output : numpy tensor (n,nI,nI)
    """
    res = np.zeros((np.shape(theta)))
    sig = np.sign(theta)
    res = sig * np.maximum((np.abs(theta) - lamb),0)
    return res

def objective_functions(V,U,w,gw,Gw, p, nu, alpha,beta,gamma,delta,ind_F):
    """
    Compute the terms (multiplied by parameters in front) composing the objective function minimized by the descent

    Parameters:
    V : numpy tensor (nI,nI,B+1)
    U : numpy tensor (nF,nF,B+1) 
    w : numpy tensor (n,nI,nI)
    gw : numpy tensor (nI,nI,A)
    Gw : numpy matrix (nI, nI) precomputed, Gw = np.einsum('lij, ls ->  ji', w, G) where G (n,A) contains the interaction functions
    p : numpy vector (nI)
    nu : numpy vector (nI)
    alpha, beta, gamma, delta : float, parameters of the descent
    ind_F : numpy array (nF): indexes of neurons in F

    Output : tuple of four floats, one for each objective function 
    """
    Vg = Star(V,gw)
    V1 = V[:,:,1:]
    B = V.shape[2] - 1
    nI = V.shape[0]
    nF = U.shape[0]
    n = w.shape[0]
    sub_mat = np.ix_(ind_F, ind_F, np.arange(B+1))
    VF = V[sub_mat]
    V1_flat = V1.flatten()
    Vg_flat = Vg.flatten()
    VF_flat = VF.flatten()
    U_flat = U.flatten()
    w_flatt = w.flatten()
    obj_star = gamma * ((B+1)**(-1)) * np.linalg.norm(V1_flat - Vg_flat)**2
    obj_VF = alpha * (nI**2) *((nF**2) * (B+1)**(-1))*np.linalg.norm(VF_flat - U_flat)**2
    obj_w = beta * (n**(-1)) * np.linalg.norm(w_flatt)**2
    obj_p = nI * delta * np.linalg.norm((np.identity(nI) - Gw)@ p - nu)**2
    return obj_star, obj_VF, obj_p, obj_w

def Descent(p0,V0,w0,alpha,beta,delta, gamma, G,nu,eta,etap,VF,pF,ind_F,N, auto_excit = True, inhib = True, oneneurexcit = False, inhibnet = False ): 
    """
    Performs the gradient descent described in Algorithm 1 (with additional possible constraints)

    Parameters
    p0 : numpy array (nI) contains the initialization of the variable p
    V0 : numpy tensor (nI,nI,B+1), initial value of V
    w0 : numpy tensor (n,nI,nI), intial value of vector family w
    alpha, beta, delta, gamma : float, parameters of the objective function
    G : numpy matrix (n,A), contains set of interaction functions
    nu : numpy array (nI) contains the spontaneous rates nu_i
    eta : float, parameter of the gradient descent, learning rate of variables V and w
    etap : float, parameter of the gradient descent, learning rate of variable p
    VF : numpy tensor (nF,nF,B+1), empirical covariance matrix using data of F
    pF : numpy tensor (nF,nF,B+1), empirical mean spiking probability using data of F 
    ind_F : indexes of neurons of F
    N : number of iterations of the gradient descent
    auto_excit : boolean, if True then autoexcitatory interactions are reconstructed, otherwise they are not reconstructed
    inhib : boolean, if True then there can be excitation and inhibition, if false there can be excitation only
    oneneurexcit : boolean, if True then arrows from the first hidden neuron should be excitatory
    inhibnet : boolean, if True then arrows from neurons of F are inhibitory

    Output
    V : numpy tensor (nI,nI,B+1), reconstructed covariance tensor
    w : numpy tensor (n, nI, nI), reconstructed weight tensor
    p : numpy array (nI), reconstrcuted mean spiking probability vector
    obj_f : numpy matrix (4,N). obj_f[i,l] contains the value of the ith objective function (multiplied by parameters in front) computed at iteration l of the descent
    """
    nI = V0.shape[0]
    n = w0.shape[0]
    B = V0.shape[2] - 1
    V = V0
    w = w0
    p = p0
    nF = VF.shape[0]
    obj_f = np.zeros((4,N))
    cum_norm_squareb1 = 0
    for l in range(N):
        gw = np.einsum('ns,nij->ijs', G, w) #(nI,nI,A)
        Gw = np.einsum('lij, ls ->  ji', w, G) #(nI,nI)
        gradV = gamma * ((B+1)**(-1))*grad1_V(V,gw) + alpha * nI**2 * (((nF**2)*(B+1))**(-1))* grad2_V(V,VF,ind_F)
        gradw1 = gamma* ((B+1)**(-1))* grad1_w(V,G,gw) 
        gradw3 = grad3_w(p,nu,Gw,G) * nI * delta
        gradp = grad1_p(p,w,nu,Gw) * nI * delta
        cum_norm_squareb1 += np.linalg.norm(gradw1.flatten())**2
            
        V = V - eta * gradV
        p = p - etap * gradp
        p[ind_F] = pF

        w = SoftThreshold(w - eta  * (gradw1 / np.sqrt(cum_norm_squareb1) + gradw3) , eta * beta / n)
        if not auto_excit:
            for i in range(nI):
                w[:,i,i] = 0
        if oneneurexcit:
            w[:,nF,:] = np.maximum(w[:,nF,:],0) #arrows from the 1st hidden neuron should be excitatory
        if not inhib :
            w = np.maximum(w,0)
        if inhibnet:
            w[:,:nF,:] = np.minimum(w[:,:nF,:],0)

        obj_star, obj_VF, obj_p, obj_w = objective_functions(V,VF,w,gw,Gw, p, nu, alpha,beta,gamma,delta,ind_F) 
        obj_f[0,l] = obj_star 
        obj_f[1,l] = obj_VF
        obj_f[2,l] = obj_p
        obj_f[3,l] = obj_w
    return V,w, p, obj_f

def Descent2(p0,V0,w0,alpha,beta,delta, gamma, G,nu,eta,etap,VF,pF,wF,ind_F,N, auto_excit = True, inhib = True, oneneurexcit = False, inhibnet = False ):
    """
    Performs the gradient descent described in Algorithm 1 (with additional possible constraints). Same as Descent but takes also in argument wF, an already known graph on the neurons of F, and w restricted to F is projected on wF at each iteration.

    Parameters
    p0 : numpy array (nI) contains the initialization of the variable p
    V0 : numpy tensor (nI,nI,B+1), initial value of V
    w0 : numpy tensor (n,nI,nI), intial value of vector family w
    alpha, beta, delta, gamma : float, parameters of the objective function
    G : numpy matrix (n,A), contains set of interaction functions
    nu : numpy array (nI) contains the spontaneous rates nu_i
    eta : float, parameter of the gradient descent, learning rate of variables V and w
    etap : float, parameter of the gradient descent, learning rate of variable p
    VF : numpy tensor (nF,nF,B+1), empirical covariance matrix using data of F
    pF : numpy tensor (nF,nF,B+1), empirical mean spiking probability using data of F 
    ind_F : indexes of neurons of F
    N : number of iterations of the gradient descent
    auto_excit : boolean, if True then autoexcitatory interactions are reconstructed, otherwise they are not reconstructed
    inhib : boolean, if True then there can be excitation and inhibition, if false there can be excitation only
    oneneurexcit : boolean, if True then arrows from the first hidden neuron should be excitatory
    inhibnet : boolean, if True then arrows from neurons of F are inhibitory

    Output
    V : numpy tensor (nI,nI,B+1), reconstructed covariance tensor
    w : numpy tensor (n, nI, nI), reconstructed weight tensor
    p : numpy array (nI), reconstrcuted mean spiking probability vector
    obj_f : numpy matrix (4,N). obj_f[i,l] contains the value of the ith objective function (multiplied by parameters in front) computed at iteration l of the descent
    """
    nI = V0.shape[0]
    n = w0.shape[0]
    B = V0.shape[2] - 1
    V = V0
    w = w0
    p = p0
    nF = VF.shape[0]
    obj_f = np.zeros((4,N))
    cum_norm_squareb1 = 0
    submat = np.ix_(np.arange(n), ind_F, ind_F)#neurons of F
    for l in range(N):
        
        gw = np.einsum('ns,nij->ijs', G, w) #(nI,nI,A)
        Gw = np.einsum('lij, ls ->  ji', w, G) #(nI,nI)
        gradV = gamma * ((B+1)**(-1))*grad1_V(V,gw) + alpha * nI**2 * (((nF**2)*(B+1))**(-1))* grad2_V(V,VF,ind_F)
        gradw1 = gamma* ((B+1)**(-1))* grad1_w(V,G,gw) 
        gradw3 = grad3_w(p,nu,Gw,G) * nI * delta
        gradp = grad1_p(p,w,nu,Gw) * nI * delta
        cum_norm_squareb1 += np.linalg.norm(gradw1.flatten())**2
            
        V = V - eta * gradV
        p = p - etap * gradp
        p[ind_F] = pF

        w = SoftThreshold(w - eta  * (gradw1 / np.sqrt(cum_norm_squareb1) + gradw3) , eta * beta / n)
        w[submat] = wF #projection on wF

        if not auto_excit:
            for i in range(nI):
                w[:,i,i] = 0
        if oneneurexcit:
            w[:,nF,:] = np.maximum(w[:,nF,:],0) #arrows from the 1st hidden neuron should be excitatory
        if not inhib :
            w = np.maximum(w,0)
        if inhibnet:
            w[:,:nF,:] = np.minimum(w[:,:nF,:],0)

        obj_star, obj_VF, obj_p, obj_w = objective_functions(V,VF,w,gw,Gw, p, nu, alpha,beta,gamma,delta,ind_F) 
        obj_f[0,l] = obj_star 
        obj_f[1,l] = obj_VF
        obj_f[2,l] = obj_p
        obj_f[3,l] = obj_w
    return V,w, p, obj_f

def IndicativeGraph(thresh,edges):
    """
    Input : 
    thresh : float, threshold to cut weak edges
    edges : numpy matrix (nI,nI)
    Returns the same graph with 1 for each positive value > thresh, and -1 for each negative value < - thresh and 0 otherwise 
    """
    res1 = (edges > thresh).astype(int) #1 where > thresh and 0 otherwise
    res2 = - (edges < - thresh).astype(int) # - 1 where < - thresh and 0 otherwise
    return res1 + res2

def generate_permutations(arr):
    """
    Compute permutations of the array arr. Yields permutations one by one to save memory.
    """
    for perm in permutations(arr):
        yield np.array(perm)

def PermutLosses(indic_true_edges, indic_recons_edges,nF):
    """
    Input : 
    indic_true_edges : numpy matrix (nI,nI), output of function IndicativeGraph
    indic_recons_edges : numpy matrix (nI,nI), output of function IndicativeGraph
    nF : number of visible neurons

    Output : 
    lossAll : int, loss for the whole graphs, i.e number of wrong arrows 
    lossF : int, loss for the graphs restricted to F
    lossHid : int, loss for edges coming to and from hidden neuron(s)
    lossFromHid : int, loss for edges coming from hidden neuron(s)
    lossToHid : int, loss for edges coming to hidden neuron(s)

    Warning : The neurons of F are the nF first ones
    """
    nI = indic_recons_edges.shape[0]
    errorsF = (indic_true_edges[:nF,:nF] != indic_recons_edges[:nF,:nF]).astype(int)
    lossF = np.sum(errorsF)
    if nI == nF: #no hidden neuron
        lossAll = lossF
        lossHid = 0
        lossFromHid = 0
        lossToHid = 0
        return lossAll, lossF, lossHid, lossFromHid, lossToHid
    else:
        ind_Fc = np.arange(nF,nI)
        ind_F = np.arange(nF)
        lossAll = nI**2 + 1 #more than the max
        for perm in generate_permutations(ind_Fc): #test every possible permutation
            ind = np.concatenate((ind_F,perm))
            submat = np.ix_(ind, ind)
            perm_recons_edges = indic_recons_edges[submat]
            errors = (indic_true_edges != perm_recons_edges).astype(int)
            lossAllperm = np.sum(errors)
            if lossAllperm < lossAll:
                submat = np.ix_(ind_Fc, ind_F)
                lossFromHid = np.sum(errors[submat])
                submat = np.ix_(ind_F, ind_Fc)
                lossToHid = np.sum(errors[submat])
                lossAll = lossAllperm
                lossHid = lossFromHid + lossToHid
    return lossAll, lossF, lossHid, lossFromHid, lossToHid

def LossNetworks(indic_true_edges, indic_recons_edges): 
    """
    Returns the number of different edges on the two indicative graphs, and the false negative and false positive losses.
    """
    errors = (indic_true_edges != indic_recons_edges).astype(int)
    er_tot = np.sum(errors)
    errors_FN = np.sum((indic_true_edges > indic_recons_edges).astype(int))
    errors_FP = np.sum((indic_true_edges < indic_recons_edges).astype(int))
    return er_tot, errors_FN, errors_FP


def EquivGraph(edges,nF):
    """
    Parameters
    edges : numpy matrix (nI,nI)
    nF : integer, number of visible neurons

    Output: numpy matrix (nF +1, nF + 1)
    Compute equivalent graph of size (nF + 1, nF + 1) where every connection to a hidden neuron is put on one neuron hidden only. 
    Connections between hidden neurons are deleted.
    """
    nI = edges.shape[0]
    if nI == nF:
        return edges
    else:
        nJ = nF + 1
        res = np.zeros((nJ,nJ))
        res[:nF,:nF] = edges[:nF,:nF]
        res[:nF,nF] = np.sum(edges[:nF,nF:], axis = 1)
        res[nF,:nF] = np.sum(edges[nF:,:nF], axis = 0)
    return res

def Losses1hid(indic_equiv_true_edges, indic_equiv_recons_edges,nF):
    """
    Input : 
    indic_equiv_true_edges : numpy matrix (nJ,nJ), output of functions EquivGraph and IndicativeGraph
    indic_equiv_recons_edges : numpy matrix (nJ,nJ), output of functions EquivGraph and IndicativeGraph
    nF : number of visible neurons
    Output : 
    lossAll : int, loss for the whole graphs, i.e number of wrong arrows (max nJ x nJ)
    lossF : int, loss for the graphs restricted to F
    lossHid : int, loss for edges coming to and from hidden neuron(s)
    lossFromHid : int, loss for edges coming from hidden neuron(s)
    lossToHid : int, loss for edges coming to hidden neuron(s)
    """
    nJ = indic_equiv_recons_edges.shape[0]
    errors = (indic_equiv_true_edges != indic_equiv_recons_edges).astype(int)
    lossF = np.sum(errors[:nF,:nF])
    if nJ == nF: #no hidden neuron
        lossAll = lossF
        lossHid = 0
        lossFromHid = 0
        lossToHid = 0
        return lossAll, lossF, lossHid, lossFromHid, lossToHid
    else:
        lossFromHid = np.sum(errors[-1,:])
        lossToHid = np.sum(errors[:,-1])
        lossAll = lossF + lossFromHid + lossToHid
        lossHid = lossFromHid + lossToHid
    return lossAll, lossF, lossHid, lossFromHid, lossToHid

def draw_directed_graph_with_proportional_width(matrix, l=None):
    """
    Draws a directed graph based on the given adjacency matrix with edge colors
    depending on the value in the matrix (1 or -1), and the arrow width based on 
    the absolute value of the matrix element at (i, j). Curved edges are used to 
    separate bidirectional edges between the same pair of nodes.

    Parameters:
    matrix (numpy array): A square matrix where:
                            - A 1 at (i, j) indicates a directed edge from node i to node j (colored blue).
                            - A -1 at (i, j) indicates a directed edge from node i to node j (colored red).
                            - A 0 at (i, j) indicates no edge.
                            - The absolute value of matrix[i, j] determines the width of the arrow.
    l (list): Optional list of node labels. Node i will be shown as l[i].
    """
    G = nx.DiGraph()
    size = matrix.shape[0]
    
    if l is None:
        l = list(range(size))
    elif len(l) != size:
        raise ValueError("Length of list l must match the number of nodes in the matrix.")

    # Add edges
    for i in range(size):
        for j in range(size):
            if matrix[i, j] != 0:
                G.add_edge(i, j)

    pos = nx.spring_layout(G)

    ax = plt.gca()
    for (i, j) in G.edges:
        color = 'blue' if matrix[i, j] > 0 else 'red'
        width = abs(matrix[i, j])
        curvature = 0.2 if (j, i) in G.edges else 0
        nx.draw_networkx_edges(
            G, pos,
            edgelist=[(i, j)],
            edge_color=color,
            width=width * 1.5,
            connectionstyle=f"arc3,rad={curvature}",
            arrowstyle='->',
            arrowsize=15
        )

    label_mapping = {i: l[i] for i in G.nodes()}

    nx.draw_networkx_nodes(G, pos, node_color='lightblue', node_size=500)
    nx.draw_networkx_labels(G, pos, labels=label_mapping, font_size=12, font_color='black')

    plt.axis('off')
    plt.show()

def ConvertSpikes(list, dt,Tmax, warn = True):
    """
    Input : list : numpy array containing spike times in seconds and filled with zeros in the end
    dt : size of a time step
    Tmax : nb of time steps (recordings duration / dt)
    warn : if True, gives a warning when several spikes are emitted during the same time step
    Output : discrete version for 300s with time step dt
    If two spikes are emitted during the same time step, only one is retained but the function prints the issue.
    """
    true_spikes = list[np.where(list>0)[0]] #keep only true spike times (and not the zeros in the end)
    ind = np.array([int(x / dt)  for x in true_spikes]) 
    res = np.zeros(Tmax)
    res[ind] += 1
    if warn:
        diff = len(ind) - len(np.unique(ind))
        if diff > 0 :
            print(diff, "of these spikes are emitted during the same time step as another spike")
    return res

def Convert_data(ind_neur_R, dt = 0.001, neurosphere = '', date = '', Nmax = 1889, warn = True): 
    """
    Retrieve spike data from indices (convert to discrete time)
    """
    nneur = np.size(ind_neur_R)

    dt = 0.001 #time step 1ms
    time_record = 300 #recording time 300s

    Tmax = int(time_record / dt) #nb of time steps

    spikes_times = np.zeros((nneur,Nmax)) #contains spike times (in seconds) (filled with zeros)
    X_data = np.zeros((nneur,Tmax)) 

    for i in range(nneur):
        ind = ind_neur_R[i]

        #retrieve spike
        name = '/'+ 'spikes_neur_' + neurosphere + '_' + date + '_' + str(ind) + '.rds'
        result = pyreadr.read_r(name)
        my_list = result[None]
        spikes_times[i,:] = np.array(my_list)[:,0] #in seconds
        X_data[i,:] = ConvertSpikes(spikes_times[i,:], dt, Tmax, warn = warn)
    return X_data