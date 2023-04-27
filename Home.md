```
from itertools import filterfalse
import scipy
import copy
import warnings
import patsy
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
from scipy.stats import logistic, norm

from zepid.causal.utils import propensity_score, stochastic_check_conditional
from zepid.causal.doublyrobust.utils import tmle_unit_bounds, tmle_unit_unbound
from zepid.calc import probability_to_odds, odds_to_probability, probability_bounds
from zepid.causal.utils import (exposure_machine_learner, outcome_machine_learner, stochastic_outcome_machine_learner,
                                stochastic_outcome_predict, missing_machine_learner, plot_kde, plot_love,
                                standardized_mean_differences, positivity, plot_kde_accuracy, outcome_accuracy,
                                check_input_data)


class TMLE_NEW:
    """
    Similar as original TMLE implementation from zepid: https://github.com/pzivich/zEpid/blob/master/zepid/causal/doublyrobust/TMLE.py
    Change 1:
    coporate the later version of targeting: use the "clever covariet" by weighting (target_gwt = True)
    This seems to be the default version in R and yields more stable result.
    If target_gwt = False, then the "clever covariet" will be include as covariate in the model. 
    This is the older version in R. We have seem some unstable result under this setting. (NOT recommended) 
    Change 2: 
    also remove the missing imputation part. for simplicity. 
    """
    
    def __init__(self, df, exposure, outcome, alpha=0.05, continuous_bound=0.0005, target_gwt = True):
        self.exposure = exposure
        self.outcome = outcome
        self.df, _, self._continuous_outcome = check_input_data(data=df,
                                                                exposure=exposure,
                                                                outcome=outcome,
                                                                estimator="TMLE",
                                                                drop_censoring=False,
                                                                drop_missing=False,
                                                                binary_exposure_only=True)

        # Detailed steps follow "Targeted Learning" chapter 4, figure 4.2 by van der Laan, Rose
        if self._continuous_outcome:
            self._continuous_min = np.min(self.df[outcome])
            self._continuous_max = np.max(self.df[outcome])
            self._cb = continuous_bound
            self.df[outcome] = tmle_unit_bounds(y=self.df[outcome], mini=self._continuous_min,
                                                maxi=self._continuous_max, bound=self._cb)
        else:
            self._cb = 0.0
        
        self.target_gwt = target_gwt
        self._out_model = None
        self._exp_model = None
        self._miss_model = None
        self._out_model_custom = False
        self._exp_model_custom = False
        self._fit_exposure_model = False
        self._fit_outcome_model = False
        self.alpha = alpha

        self.QA0W = None
        self.QA1W = None
        self.QAW = None
        self.g1W = None
        self.g0W = None
        self.m1W = None
        self.m0W = None
        self._epsilon = None

        self.average_treatment_effect = None
        self.average_treatment_effect_ci = None
        self.average_treatment_effect_se = None

    def exposure_model(self, model, custom_model=None, bound=False, print_results=True):
        """Estimation of Pr(A=1|L), which is termed as g(A=1|L) in the literature
        Parameters
        ----------
        model : str
            Independent variables to predict the exposure. Example) 'var1 + var2 + var3'
        custom_model : optional
            Input for a custom model that is used in place of the logit model (default). The model must have the
            "fit()" and  "predict()" attributes. SciKit-Learn style models are supported as custom models. In the
            background, TMLE will fit the custom model and generate the predicted probablities
        bound : float, list, optional
            Value between 0,1 to truncate predicted probabilities. Helps to avoid near positivity violations.
            Specifying this argument can improve finite sample performance for random positivity violations. However,
            truncating weights leads to additional confounding. Default is False, meaning no truncation of
            predicted probabilities occurs. Providing a single float assumes symmetric trunctation, where values below
            or above the threshold are set to the threshold value. Alternatively a list of floats can be provided for
            asymmetric trunctation, with the first value being the lower bound and the second being the upper bound
        print_results : bool, optional
            Whether to print the fitted model results. Default is True (prints results)
        """
        self._exp_model = self.exposure + ' ~ ' + model
        self.__mweight = model

        # Step 3) Estimation of g-model (exposure model)
        if custom_model is None:
            fitmodel = propensity_score(self.df, self._exp_model, print_results=print_results)
            self.g1W = fitmodel.predict(self.df)

        # User-specified prediction model
        else:
            self._exp_model_custom = True
            data = patsy.dmatrix(model + ' - 1', self.df)
            self.g1W = exposure_machine_learner(xdata=np.asarray(data),
                                                ydata=np.asarray(self.df[self.exposure]),
                                                ml_model=copy.deepcopy(custom_model),
                                                print_results=print_results)

        self.g0W = 1 - self.g1W
        if bound:  # Bounding predicted probabilities if requested
            self.g1W = probability_bounds(self.g1W, bounds=bound)
            self.g0W = probability_bounds(self.g0W, bounds=bound)
            
        self._fit_exposure_model = True


    def outcome_model(self, model, custom_model=None, bound=False, print_results=True,
                      continuous_distribution='gaussian'):
        """Estimation of E(Y|A,L,M=1), which is also written sometimes as Q(A,W,M=1) or Pr(Y=1|A,W,M=1). Estimation
        of this model is based on complete observations of Y only
        Parameters
        ----------
        model : str
            Independent variables to predict the exposure. Example) 'var1 + var2 + var3'
        custom_model : optional
            Input for a custom model that is used in place of the logit model (default). The model must have the
            "fit()" and  "predict()" attributes. Both sklearn and supylearner are supported as custom models. In the
            background, TMLE will fit the custom model and generate the predicted values
        bound : bool, optional
            This argument should ONLY be used if the outcome is continuous. Value between 0,1 to truncate the bounded
            predicted outcomes. Default is `False`, meaning no truncation of predicted outcomes occurs (unless a
            predicted outcome is outside the bounded continuous outcome). Providing a single float assumes symmetric
            trunctation. A list of floats can be provided for asymmetric trunctation.
        print_results : bool, optional
            Whether to print the fitted model results. Default is True (prints results)
        continuous_distribution : str, optional
            Distribution to use for continuous outcomes. Options are 'gaussian' for normal distributions and 'poisson'
            for Poisson distributions
        """
        if self.exposure not in model:
            warnings.warn("It looks like '" + self.exposure + "' is not included in the outcome model.")

        self._out_model = self.outcome + ' ~ ' + model

        cc = self.df.copy()

        # Step 1) Prediction for Q (estimation of Q-model)
        if custom_model is None:  # Logistic Regression model for predictions
            self._continuous_type = continuous_distribution
            if self._continuous_outcome:
                if (continuous_distribution == 'gaussian') or (continuous_distribution == 'normal'):
                    f = sm.families.family.Gaussian()
                elif continuous_distribution == 'poisson':
                    f = sm.families.family.Poisson()
                else:
                    raise ValueError("Only 'gaussian' and 'poisson' distributions are supported")
                log = smf.glm(self._out_model, cc, family=f).fit()
            else:
                f = sm.families.family.Binomial()
                log = smf.glm(self._out_model, cc, family=f).fit()

            if print_results:
                print('==============================================================================')
                print('Outcome Model')
                print(log.summary())
                print('==============================================================================')

            # Step 2) Estimation under the scenarios
            dfx = self.df.copy()
            dfx[self.exposure] = 1
            self.QA1W = log.predict(dfx)
            dfx = self.df.copy()
            dfx[self.exposure] = 0
            self.QA0W = log.predict(dfx)

        # User-specified model
        else:
            self._out_model_custom = True
            data = patsy.dmatrix(model + ' - 1', cc)

            dfx = self.df.copy()
            dfx[self.exposure] = 1
            adata = patsy.dmatrix(model + ' - 1', dfx)
            dfx = self.df.copy()
            dfx[self.exposure] = 0
            ndata = patsy.dmatrix(model + ' - 1', dfx)

            self.QA1W, self.QA0W = outcome_machine_learner(xdata=np.asarray(data),
                                                           ydata=np.asarray(cc[self.outcome]),
                                                           all_a=adata, none_a=ndata,
                                                           ml_model=copy.deepcopy(custom_model),
                                                           continuous=self._continuous_outcome,
                                                           print_results=print_results)

        if not bound:  # Bounding predicted probabilities if requested
            bound = self._cb

        # This bounding step prevents continuous outcomes from being outside the range
        self.QA1W = probability_bounds(self.QA1W, bounds=bound)
        self.QA0W = probability_bounds(self.QA0W, bounds=bound)
        self.A = self.df[self.exposure]
        self.QAW = self.QA1W * self.A + self.QA0W * (1 - self.A)
        self._fit_outcome_model = True

    def fit(self):
        """Calculate the effect measures from the predicted exposure probabilities and predicted outcome values using
        the TMLE procedure. Confidence intervals are calculated using influence curves.
        Note
        ----
        Exposure and outcome models must be specified prior to `fit()`
        Returns
        -------
        TMLE gains `risk_difference`, `risk_ratio`, and `odds_ratio` for binary outcomes and
        `average _treatment_effect` for continuous outcomes
        """
        if (self._fit_exposure_model is False) or (self._fit_outcome_model is False):
            raise ValueError('The exposure and outcome models must be specified before the psi estimate can '
                             'be generated')

        # Step 4) Calculating clever covariate (HAW)
            
        ### Update here ############################################################
        ## mimic with R: https://github.com/cran/tmle/blob/master/R/tmle.R#L1583-L1601
        ## fitting as weighting for the smart coveratie
        
        if self.target_gwt:
            wt = self.A/self.g1W + (1-self.A)/self.g0W
            H1W = self.A
            H0W = self.A - 1 
            ## for A = 1, H1W + H0W = 1
            ## for A = 0, H1W + H0W = -1

            # Step 5) Estimating TMLE
            f = sm.families.family.Binomial()
            self.y = self.df[self.outcome]

            self.epsilon_model = sm.GLM(
                endog = self.y, 
                exog = np.column_stack((H1W, H0W)), 
                offset = np.log(probability_to_odds(self.QAW)),
                family=f, 
                missing='drop', 
                freq_weights = wt).fit()

            self._epsilon = self.epsilon_model.params

            self.Qstar1 = logistic.cdf(np.log(probability_to_odds(self.QA1W)) + self._epsilon[0])
            self.Qstar0 = logistic.cdf(np.log(probability_to_odds(self.QA0W)) - self._epsilon[1])
            self.Qstar = self.epsilon_model.predict(np.column_stack((H1W, H0W)), offset=np.log(probability_to_odds(self.QAW)))
        else:
            ## use cleaver covariate as adjustment (original Zepid)
            
            H1W = self.A / self.g1W
            H0W = -(1 - self.A) / self.g0W
            HAW = H1W + H0W

            # Step 5) Estimating TMLE
            f = sm.families.family.Binomial()
            y = self.df[self.outcome]
            self.epsilon_model = sm.GLM(y, np.column_stack((H1W, H0W)), offset=np.log(probability_to_odds(self.QAW)),
                         family=f, missing='drop').fit()
            self._epsilon = self.epsilon_model.params
            self.Qstar1 = logistic.cdf(np.log(probability_to_odds(self.QA1W)) + self._epsilon[0] / self.g1W)
            self.Qstar0 = logistic.cdf(np.log(probability_to_odds(self.QA0W)) - self._epsilon[1] / self.g0W)
            self.Qstar = self.epsilon_model.predict(np.column_stack((H1W, H0W)), offset=np.log(probability_to_odds(self.QAW)))
               
        
        ########################################################################
        H1W = self.df[self.exposure] / self.g1W
        H0W = -(1 - self.df[self.exposure]) / self.g0W
        HAW = H1W + H0W
        
        # Step 6) Calculating Psi
        if self.alpha == 0.05:  # Without this, won't match R exactly. R relies on 1.96, while I use SciPy
            zalpha = 1.96
        else:
            zalpha = norm.ppf(1 - self.alpha / 2, loc=0, scale=1)

        # p-values are not implemented (doing my part to enforce CL over p-values)
        if self._continuous_outcome:
            # Calculating Average Treatment Effect
            self.Qstar = tmle_unit_unbound(self.Qstar, mini=self._continuous_min, maxi=self._continuous_max)
            self.Qstar1 = tmle_unit_unbound(self.Qstar1, mini=self._continuous_min, maxi=self._continuous_max)
            self.Qstar0 = tmle_unit_unbound(self.Qstar0, mini=self._continuous_min, maxi=self._continuous_max)

        self.average_treatment_effect = np.nanmean(self.Qstar1 - self.Qstar0)
        
        # Influence Curve for CL
        y_unbound = tmle_unit_unbound(self.df[self.outcome], mini=self._continuous_min, maxi=self._continuous_max)
        
        ## align with R: https://github.com/cran/tmle/blob/master/R/tmle.R#L1356
        ic = HAW * (y_unbound - self.Qstar) + self.Qstar1 - self.Qstar0 - self.average_treatment_effect
        
        seIC = np.sqrt(np.nanvar(ic, ddof=1) / self.df.shape[0])
        self.average_treatment_effect_se = seIC
        self.average_treatment_effect_ci = [self.average_treatment_effect - zalpha * seIC,
                                            self.average_treatment_effect + zalpha * seIC]
        z_score = self.average_treatment_effect/self.average_treatment_effect_se
        self.average_treatment_effect_pval = scipy.stats.norm.cdf(-abs(z_score))*2
        
    def summary(self, decimal = 2):

        print('======================================================================')
        print(f'                        Targeted Maximum Liklihood Estimation ')
        print('======================================================================')
        print(f'Average Treatment Effect: ', round(self.average_treatment_effect, decimal))
        print(f'% 95 two-sided CI       : ({round(self.average_treatment_effect_ci[0], decimal)}, {round(self.average_treatment_effect_ci[1], decimal)})')
        print(f'P-value: {round(self.average_treatment_effect_pval, 5)}')
        print('======================================================================')
```